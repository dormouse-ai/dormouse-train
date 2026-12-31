# REWRITE-PRACTICES: ranked practices beyond Lean + OpenSpec

Date: 2026-12-12. Docs only; no code edits, no commit, no runs beyond
cheap greps/reads. Companion to `research/ENGINE-V3-BLUEPRINT.md`
(phases 0-4, R1-R9 gates, section 8 acceptance) and
`research/CI-AUDIT.md` (P0 list). This doc ranks 10 candidate practices
by (incident killed) / (cost), each with: (a) defect class + our concrete
incident, cite verified this session unless marked UNVERIFIED;
(b) phase placement in blueprint phases 0-4 or `verify/`;
(c) cost, grounded in measured repo size; (d) exact gate
command/convention; (e) verdict ADOPT-NOW / ADOPT-LATER / REJECT.

Measured this session (`wc`/`grep`, 2026-12-12): `src/` 115 `.py`
files, 30,095 physical lines (blueprint code-line count today 24,385,
`ENGINE-V3-BLUEPRINT.md:23`); `tests/` 133 files, 25,074 lines,
1,182 `def test_` functions. `configs/*.toml` = 45 files.
Hypothesis `>=6` (dev extra) is already locked (`uv.lock:338`, grep
verified) with **zero** `@given` uses in `tests/` (grep verified, 0
matches). No mutmut/cosmic-ray config exists (grep of `*.toml`, 0
matches). No `tok_s`/VRAM gate exists in `.github/workflows/`
(grep verified, 0 matches).

## 1. (rank 1) Probe-noise statistics: multi-replica plateau-incidence gates

(a) Defect class: a single-delta promotion gate used inside a chaotic
regime, where run-to-run nondeterminism exceeds the gate width, so the
verdict is noise dressed as evidence. Incident (verified,
`research/CLIP-REDESIGN.md:480-489`): the bounds-only clip arm has
**identical math** to the replica control, runs diverge **+1.480
@799 steps and -0.211 @1599** purely from rerun nondeterminism;
gate was one-sided `delta@1599 <= +0.02` — the identical-math spread
(1.480) is 74x the gate width. The v1 arm's +0.487 failure exceeded
the spread and stands; v2's numerical pass is explicitly "not
evidence" (`CLIP-REDESIGN.md:480-487`). Plateau proxy also diverged:
max 100-step eval rise in 900-1599 = +1.086 (v2) vs +1.933 (replica)
vs +0.031 (v1) (`CLIP-REDESIGN.md:491-495`).
Quantification (computed this session from that one pair; single-pair
sigma is a pilot estimate, itself unreliable): treating the pair
difference as sqrt(2)*sigma gives sigma~1.05 @799, sigma~0.15 @1599.
Replicas/arm to get SE(delta) <= 0.02 (gate width) are ~5,476 @799 and
~112 @1599 — both infeasible. Conclusion is not "run more replicas to
resolve 0.02"; it is that a 0.02 single-point gate in the unstable
regime is **unresolvable at any affordable n** and must be replaced.
Plateau *incidence* (binary per replica: did max 100-step rise in the
final window exceed a pre-set excursion threshold) is resolvable:
detecting incidence 0.5 -> 0.1 needs ~17 replicas/arm (80% power,
alpha 0.05, normal approx., computed this session); 0.5 -> 0.25 needs
~55/arm. At ~16 min per 1600-step probe (963 s measured,
`CLIP-REDESIGN.md:461-462`), 17x2 replicas ~ 9 GPU-hours — affordable
only for clip-class decisions, which is the point: most such arms
should exit as no-ship after a high-incidence pilot in both arms.
(b) Phase 0, as protocol (applies to every phase's quality gate);
harness script lives in `verify/`.
(c) Cost: protocol + reporting template 1-2 agent-hours, 0 src LOC;
optional `verify/probe_report.py` ~150 LOC, +2 ah. GPU cost is the
real cost and is already being spent on single probes that cannot
decide anything.
(d) Gate convention (add to every OpenSpec change with a quality
gate): no `delta_eval` verdict with n=1 replica/arm. Probe reports
must print per arm: n, plateau-incidence (excursions/total), median
final eval, and 95% CI of the delta. A claim passes only if the CI
excludes the harm bound (+0.02) **or** incidence differs at the
pre-registered threshold with the powered n; otherwise the verdict
recorded is UNRESOLVABLE/NO-SHIP, never pass.
(e) **ADOPT-NOW.** Cheapest practice on this list; it would have
saved the v2 clip probe's false pass and is a precondition for
practices 2 and 7 below meaning anything.

## 2. (rank 2) Pre-registered experiment protocols + ADR per module replacement

(a) Defect class: post-hoc gate editing — thresholds moved after
results are seen, so the gate certifies whatever happened. Our
record is mixed, which is why this ranks high: the good precedent is
real (`research/TRAIN-UNDERSTANDING.md:163-180` pre-registers the
+1.0pt compositional / BPB <= +0.01 promotion rule "before the first
compositional eval, then they do not move"), and the risky precedent
is also real: the fp4-dw gate appears first as two-sided `|delta_eval|`
FAIL, then as one-sided `delta_eval <= +0.02` in the blueprint
(`ENGINE-V3-BLUEPRINT.md:198,358`) — a defensible refinement, but
exactly the edit shape that must be ADR-gated, because pre-registering
a width (0.02) below the noise floor (practice 1: spread 1.480) makes
the pre-registration certify noise.
(b) Phase 0 (template); per-replacement ADR in each phase's OpenSpec
change (phases 1-4).
(c) Cost: template + instructions 2-3 ah, ~80 LOC of markdown;
per-change cost is minutes (the numbers must be written down before
the run starts).
(d) Gate: every OpenSpec change directory gains `prereg.md`
committed **before** the first gate run, containing: metric,
threshold, n/replicas (per practice 1), seed, config sha. CI check:
`git log --follow --diff-filter=A -- openspec/changes/<name>/prereg.md`
predates the first results artifact; any later edit to gate numbers
requires `adr-<n>.md` in the same change stating what result
motivated the edit. Blueprint acceptance addition A2 (end of doc).
(e) **ADOPT-NOW.** Near-zero cost; without it, practices 1, 5, 8, 9
all degrade into fitted thresholds.

## 3. (rank 3) Supply-chain hardening (subset now, SBOM later)

(a) Defect class: an untrusted or drifting merge/release path —
secret scanned only after merge, mutable install rewriting the
manifest in-runner, publish job holding credentials. Verified
incidents/gaps (`research/CI-AUDIT.md`): `origin/main` still runs
`sed` + `uv add` + non-frozen sync (fix exists only unmerged),
`CI-AUDIT.md:83-88`; secrets job is weekly+main only, "a secret in a
PR branch is not scanned until after merge", `CI-AUDIT.md:105`;
release build job holds `KERNELS_TOKEN` and `contents: write` while
executing repo code, `CI-AUDIT.md:129`; no SHA256 of `dist/*` in
release notes (P0-7, `ENGINE-V3-BLUEPRINT.md:482-484`); actions
pinned to majors, nothing to a SHA, `CI-AUDIT.md:46-48`; deps job
uses unpinned `pip install uv`, `CI-AUDIT.md:106`; only `check` is a
required context, 0 approvals, `enforce_admins:false`, no CODEOWNERS,
`CI-AUDIT.md:58-60`. This is blueprint Phase-0 P0 items 3-7
(`ENGINE-V3-BLUEPRINT.md:467-487`) — already decided, restated here
because it outranks every code practice: a red ratchet on clean main
(19 FAILs, `CI-AUDIT.md:98`) plus this gap means today's green is
unverifiable end-to-end.
(b) Phase 0. SBOM/provenance (SLSA-style) deferred to release phase:
no external consumer of artifacts exists yet beyond the wheel smoke
install (`CI-AUDIT.md:129`), so provenance tooling now buys paper.
(c) Cost (from `CI-AUDIT.md` dimension tables, agent-hours): frozen
sync landing 0.5-1 h (`CI-AUDIT.md:92`); secrets-on-PR trigger
0.25 h (`CI-AUDIT.md:111`); protection settings 0.25 h + triage
setFailed 0.5 h (`CI-AUDIT.md:61`); CODEOWNERS 0.25 h
(`CI-AUDIT.md:143`); release credential split 2-3 h
(`CI-AUDIT.md:133`); artifact hashes ~0.5 h. Now-subset total
~4-6 ah. SBOM later: 4-8 ah + release-job minutes.
(d) Exact gates (blueprint section 5.3 verify lines, reused):
`grep -rn 'uv add' .github/workflows/` empty; `grep -rn 'uv sync
--frozen' .github/workflows/` hits in all 4 syncing files; secrets
job trigger includes `pull_request:`; release notes contain
`sha256sum dist/*` output; `gh api .../branches/main/protection`
shows `enforce_admins:true` and required contexts incl. the new
fast/verify jobs; `.github/CODEOWNERS` present with `.github/`
human-only. Convention: all third-party actions SHA-pinned
(kernels-repo precedent, `CI-AUDIT.md:46-48`).
(e) **ADOPT-NOW (hardening subset); ADOPT-LATER (SBOM/provenance)**
when a release consumer appears. Rejecting the subset is not
available: it is already P0.

## 4. (rank 4) Property-based testing (Hypothesis) vs numpy oracle + config round-trip

(a) Defect class: fixed-example tests that sample one point of a
shape/scale space and miss the corner where the kernel or loader is
wrong. Verified incidents: (i) `config_load.py` silently dropped
`step_jepa_weight` (explicit per-field kwargs, default 0.0 replaced
TOML 1.0); first arm-B trained **107 steps as a second control**
before the journal gave it away (`research/JEPA-INTEGRATION.md:56-59`)
— a round-trip property over all fields/configs kills this class
directly (partial coverage exists:
`test_every_model_config_field_round_trips_through_a_toml`,
`tests/test_config_keys.py:127`, grep-verified; the property extends
it to all 45 shipped configs). (ii) fp4-dw scale-grad rel err median
**0.278 pre-fix -> 0.0044** with the deferred-stash identity
(`ENGINE-V3-BLUEPRINT.md:358` citing SPEED-100K) — a scale/shape
sweep property, not a fixed example. (iii) ternary `.scale` spike
**1.36e33 grad on `beta.scale`** (`research/STABLE-SCALE.md:75`) —
sign/positivity properties over random scales. (iv) old-engine
`eps=0` zero-row NaN and silent tiny-scale clamp
(`research/V3-CPP-AUDIT.md:59`, audit-doc cite, code not re-read this
session — UNVERIFIED at primary source). Kernel parity today is
fixed-input compare (blueprint section 4.1); property tests add the
random-input oracle edge (numpy reference) that fixed shapes miss.
(b) Config round-trip: Phase 0/1 (with `core/` config consolidation).
Kernel properties: Phase 3 (kernel consolidation), mirrors for Lean
L2/L3/L4 rows (`ENGINE-V3-BLUEPRINT.md:409-411` already specify
"property test" as the mirror — this practice *is* those mirrors).
(c) Cost: dependency already locked (0 install risk); 8-16 ah to
write strategies + oracles for quantise/rmsnorm/softmax/KDA/config,
~300-500 LOC of tests (against 1,182 existing test functions, this
is additive, CPU-cheap). CI: +2-5 CPU-min in `check`.
(d) Gate: `uv run --no-sync python -m pytest tests/test_properties.py
tests/test_config_keys.py -q` green in `check`; convention:
Hypothesis strategies live beside the oracle they check
(`verify/references/`), `max_examples` pinned in the test, and every
shipped `configs/*.toml` (45 files) either round-trips or refuses by
name (`LoudError`) — zero silently-dropped fields.
(e) **ADOPT-NOW.** The dependency is already paid for; the incidents
are measured, and two Lean mirrors already demand this shape.

## 5. (rank 5) Performance/VRAM ratchet in CI (tok/s + peak VRAM, named configs)

(a) Defect class: silent speed/memory regression merged green
because nothing measures it. Verified gap: no workflow references
`tok_s` or VRAM (grep verified, 0 matches); the nightly regression
step calls a **nonexistent `make regression` target** and cannot
pass (`CI-AUDIT.md:103,166-169`); measured wins that a ratchet must
protect: Adam bucket 395->2 launches, 21.0->9.0 ms isolated
(`ENGINE-V3-BLUEPRINT.md:363`), clean reference 25,340 tok/s, step
0.3233 s, peak **3.045 GiB** @191M/8192 (`ENGINE-V3-BLUEPRINT.md:24`).
Blueprint acceptance item 5 already requires tok/s >= incumbent
(`ENGINE-V3-BLUEPRINT.md:563-566`) but as a phase-end measurement,
not a per-PR ratchet.
(b) Phase 1 (after zero-sync lands, so the baseline is the new
single path); job runs nightly/on-merge on the self-hosted GPU
runner, **never per-PR blocking** (card-bound by design,
`ENGINE-V3-BLUEPRINT.md:453`).
(c) Cost: bench harness `verify/bench/` already in blueprint budget
(~2,500 LOC `verify/` total); ratchet wiring 6-12 ah. Blocking risk
is runner availability: `GPU_RUNNER_ONLINE` state UNVERIFIED
(`CI-AUDIT.md:222-223` — probe died on TLS hang). CI minutes: one
200-step bench ~2-4 GPU-min nightly.
(d) Gate command (nightly job): bracketed same-window bench per
blueprint section 2 protocol — `tok/s >= 0.95 * baseline_tok_s` and
`peak_GiB <= 1.05 * 3.045` for `train138m.toml` shape, baselines
stored in `verify/bench/baselines.json` with the commit that set
them; regression of either number fails the nightly job and opens
the auto-issue (mechanism exists, `CI-AUDIT.md:117`).
(e) **ADOPT-LATER (Phase 1, nightly-non-blocking until the runner
is proven).** Adopting it as a per-PR gate now would gate merges on
an unverified runner.

## 6. (rank 6) Determinism CI job (bitwise seed-rerun nightly; eager-vs-graph parity recorded)

(a) Defect class: nondeterminism nobody notices until a probe
verdict depends on it. Two verified facts pull in opposite
directions: CPU determinism infrastructure exists and is tested —
`tools/repro.py` runs in `check` via `make repro`
(`CI-AUDIT.md:102`), and `tests/test_reproducibility.py:1-6` proves
bit-identical loss + checkpoint tensors + window digest for
identical/resumed CPU runs (tiny 3-layer/128-wide shape,
`test_reproducibility.py:24-34`). But on GPU the identical-math
rerun pair diverged by 1.480 (`CLIP-REDESIGN.md:482-483`) — so a
GPU bitwise gate today would be red by measurement, not by defect.
Value of the job is therefore split: CPU bitwise rerun (must pass)
plus GPU eager-vs-graph parity *recorded* as a number (tolerance
from spec, blueprint section 4.1), not asserted bitwise.
(b) `verify/` nightly (CPU part can join `check` immediately);
GPU parity recording with Phase 1 zero-sync (the phase whose gate
is already "paired 200-step delta <= 0.02", `ENGINE-V3-BLUEPRINT.md:535`).
(c) Cost: 2-4 ah wiring; CPU repro ~1-3 min; GPU parity record
~5 min nightly. No new runner needed for the CPU half.
(d) Gates: `make repro` twice in nightly, digests equal (exit 0);
`verify/parity/` eager-vs-graph max delta printed into the nightly
log artifact each run, trend-alarmed at 2x the Phase-1 recorded
value. Convention: a bitwise claim is only ever made about the CPU
job; GPU numbers are labelled with their tolerance.
(e) **ADOPT-LATER (nightly, split form).** ADOPT-NOW only for the
CPU half, which is already mostly there — the addition is the
nightly double-run, not new machinery.

## 7. (rank 7) Mutation testing gates per phase (targeted, not whole-repo)

(a) Defect class: tests that pass while the guarded behavior is
deleted — green suite, dead guard. Verified/plausible incidents:
(i) the project's canonical case: KDA spun **3,126 forward / 0
backward with all tests green** (cited secondhand at
`research/V3-CPP-AUDIT.md:94` "per repo AGENTS.md"; primary source
not located in the train tree this session — **UNVERIFIED at
primary source**, treated as reported). (ii) `tools/anti_slop.py`
allowlist keys on hardcoded line numbers (`eightbit_triton.py:269-274`)
that rot silently on any edit above them (`CI-AUDIT.md:104`) — a
mutation-class false-green. (iii) the 107-step silent-control run
(practice 4) passed a 436-test suite before the journal caught it
(`JEPA-INTEGRATION.md:67` reports suite size at fix time).
(b) `verify/` stage, per phase: mutants target only files the phase
touches (Phase 1: counters/journal/step; Phase 3: kernels; Phase 4:
resume keys, config loader).
(c) Cost: mutmut/cosmic-ray not present (grep verified) — adding one
dev tool 1-2 ah; targeted run scoped to touched files over a subset
of the 1,182 tests: +10-20 CI-min per phase PR. Whole-repo mutation
on 30,095 src lines is hours of CI per run — rejected in that form
(see REJECT list).
(d) Gate convention: each phase's OpenSpec change lists its mutant
set (e.g. "delete counter increment", "swap resume key",
"flip clamp sign", "drop config field") and the named test that
must go red for each; `verify/run_all.sh` grows a `mutation` step
run only on phase PRs. A mutant that survives is a finding in the
change's evidence, fixed by a test, not by deleting the mutant.
(e) **ADOPT-LATER (targeted per-phase).** The evidence says tests
can be green over dead mechanisms; it does not justify a repo-wide
score gate.

## 8. (rank 8) Shadow-mode promotion harness — in `verify/`, never in `src/`

(a) Defect class: a kernel that passes fixed-shape parity but
diverges on live batch distributions (the dw-stash cliff onset was
step 359, invisible to step-0 checks: rel err 0.278 median pre-fix,
cliff gone @500 post-fix, `ENGINE-V3-BLUEPRINT.md:358`). Promotion
proof standard already met twice in tree — Adam bucket bitwise
(max rel err 0.0) and MoE E=1 fastpath bitwise 0.0
(`ENGINE-V3-BLUEPRINT.md:341-342`) — but both are fixed-input
compares. Shadow mode extends the same compare to live batches:
new op computes alongside the oracle, outputs diffed, swap only
after a parity window. **Form constraint (binding):** blueprint R8
bans `*_mode="...shadow"` and env switches in engine `src/`
(`ENGINE-V3-BLUEPRINT.md:316`); shadow must live in `verify/`
(R9 one-way arrow, `ENGINE-V3-BLUEPRINT.md:50`), driven offline or
by replaying journaled batches — not as a runtime flag.
(b) Phase 3, per kernel promotion (the per-op OpenSpec changes
already enumerate: ternary, rmsnorm, softmax, kda, lowbit-mm,
adam-bucket, clip-epilogue).
(c) Cost: harness in `verify/` 12-24 ah first time, then ~1-2 ah
per promotion; GPU minutes per window (replay of N journaled
batches). No src LOC (R9).
(d) Gate convention: promotion change records in its evidence:
shadow window length (steps/batches), max abs/rel diff vs oracle,
counter deltas; swap allowed only if diffs within the spec's
`TOLERANCE:` line (runner refuses without it,
`ENGINE-V3-BLUEPRINT.md:339`). The old implementation is deleted in
the same change (blueprint section 2 rule).
(e) **ADOPT-LATER (Phase 3 per-op promotions), MODIFIED form.**
As a runtime mode in `src/` it is REJECTED by R8; as a `verify/`
harness it is the natural extension of a proof standard the repo
has already met twice.

## 9. (rank 9) Grammar fuzzing CI for checkpoint/config/journal parsers

(a) Defect class: malformed/truncated input files crash, hang, or
— worse — are silently coerced (the loader-drop incident,
practice 4, is semantic rather than grammatical). **No documented
grammar-crash incident was found this session (UNVERIFIED as an
incident class)** — parsers are stdlib-shaped surfaces (TOML
config, torch checkpoint, JSONL journal), and the measured failures
near them are identity/completeness failures (resume `_RESUME_KEYS`
misses same-shape changers, `research/STABLE-SCALE.md:77`; journal
unbounded in-RAM growth, `ENGINE-PRO.md:61`), which fuzzing does
not address. This practice therefore ranks last among adoptions:
real but unproven value here.
(b) Phase 1 (journal/checkpoint, zero-sync touches both);
`verify/` fuzz targets, nightly or on-change.
(c) Cost: 6-12 ah (Hypothesis strategies generating mutated
TOML/JSONL/checkpoint bytes; assertion is "raises `LoudError` or
parses, never crashes/hangs/silently-defaults"); CI +2-5 CPU-min.
Hypothesis is already locked (practice 4) — no Atheris/coverage-guided
fuzzer needed for structured formats.
(d) Gate: `pytest tests/test_fuzz_parsers.py -q` in nightly;
convention: every parser entry point (`config_load`, checkpoint
`load`, journal replay) has a fuzz target whose failures shrink to
a regression test in the same change.
(e) **ADOPT-LATER.** Cheap once Hypothesis strategies exist
(practice 4), but adopted on plausibility, not on a measured
incident — say so in the phase plan.

## 10. (rank 10) TLA+/lightweight protocol model for trainer/resume/graph lifecycle

(a) Defect class: illegal lifecycle sequences (capture during
train, resume past a same-shape function-changer, counter check on
the wrong rank) that unit tests sample but never exhaust.
Verified near-incidents: resume `_RESUME_KEYS` misses same-shape
function changers (`rope`, `kda_chunk`, `kda_gamma`, `delta_*`,
`moe_dispatch`, ... `STABLE-SCALE.md:77`) — a state-machine
completeness bug; per-rank `counters.check()` under DDP can raise
on one rank and hang the others at the next collective
(`research/TWO-GPU-DDP.md:27`, via grep cite); journal trade is
stated as "≤50 records lost on kill" (`ENGINE-V3-BLUEPRINT.md:275-276`)
— a protocol property currently carried as prose. Counter681:
a crash-injection harness already exists in miniature —
`tests/test_reproducibility.py:37-49` monkeypatches save/step to
crash at a checkpoint boundary — which is the lightweight-model
shape this practice needs, minus the state table.
(b) `verify/` + Phase 1/2 (journal async and pinned pipeline
change the lifecycle); Phase 4 for resume-key completeness.
(c) Full TLA+ (toolbox, spec, refinement): 40-80 ah and a new
toolchain skill, for one trainer lifecycle — disproportionate.
Lightweight form: an explicit boundary state table
(capture/train/eval/checkpoint/flush/resume legal transitions)
 enforced by exhaustive sequence tests extending the existing
Crash harness: 6-10 ah, ~200-300 LOC tests.
(d) Gate convention: `verify/lifecycle_test.py` enumerates all
transition sequences up to length ~6 over the boundary ops and
asserts: no double-capture, resume refuses on any `_RESUME_KEYS`
delta (incl. the `kda_chunk` 64->128 unit already specified,
`ENGINE-V3-BLUEPRINT.md:583-584`), journal loss on kill <= 50
records. Runs in the `verify` stage.
(e) **ADOPT-LATER in lightweight form only; full TLA+ REJECTED**
(see REJECT list: the team already carries Lean for math specs;
a second formal toolchain for one lifecycle is not justified).

## Top-5 adoption order

| # | practice | phase | cost (agent-h) | cumulative |
|---|---|---|---:|---:|
| 1 | probe-noise protocol (practice 1) | 0 | 1-2 | 1-2 |
| 2 | pre-register + ADR (practice 2) | 0 | 2-3 | 3-5 |
| 3 | supply-chain subset (practice 3) | 0 | 4-6 | 7-11 |
| 4 | property-based tests (practice 4) | 0/1 config, 3 kernels | 8-16 | 15-27 |
| 5 | perf/VRAM ratchet, nightly (practice 5) | 1 | 6-12 | 21-39 |

Rationale: 1-3 are protocol/settings (no code risk, kill false
verdicts and unverifiable merges today); 4 is the largest
measured-incident yield per line; 5 needs the Phase-1 baseline
and a proven GPU runner. Practices 6-10 follow in rank order at
their phase placements (6: nightly verify; 7: per-phase;
8: Phase-3 promotions; 9: Phase 1; 10-light: Phase 1/2/4).

## REJECT list (assessed honestly)

- **Total Lean verification of the trainer — REJECT.** Lean L1-L5
  for *kernel math alone* is estimated 15-28 agent-days
  (`ENGINE-PRO.md:216-220`: L1 2-3 d ... L5 5-10 d). The trainer is
  IO, graph capture, filesystem and GPU-launch lifecycle — the
  part Lean proves worst and tests prove best (Crash harness,
  practice 10-light). Total verification multiplies the 15-28 d by
  an order of magnitude for the least formalizable third of the
  system, and blocks phases 1-4 (blueprint deliberately gates only
  the `kda-recurrence` capability on L5,
  `ENGINE-V3-BLUEPRINT.md:593-596`). Keep Lean where it is:
  spec layer, 0 runtime cost, mirrors in property tests.
- **Chaos engineering — REJECT.** There is no distributed
  production service to chaos-test: one trainer, 1-2 consumer
  GPUs, single journal file. The valuable kernel of the idea —
  kill/crash at boundaries — already exists as deterministic
  crash injection (`test_reproducibility.py:37-49`). Randomized
  fault injection on a single-GPU trainer buys nondeterminism the
  repo cannot afford to debug (practice 1's spread is already the
  problem, not the tool).
- **Rust rewrite of the engine/trainer — REJECT.** Hand-written
  backward in C++/Rust re-opens the silent-zero-gradient class
  (practice 7a) and discards torch autograd + Triton iteration
  speed (`research/V3-CPP-AUDIT.md:94`). Rust's already-planned
  place is the *serve* runtime/loader (separate repo,
  `V3-CPP-AUDIT.md:129`: loader safety, one binary, fuzz gate) —
  inference, not training. Rewriting the 6,800-line target engine
  in Rust to gain type safety it already gets from mypy-strict +
  property tests is negative expected value.
- **100% mutation score mandate — REJECT (as a mandate).**
  Equivalent mutants (counter increments, dead defensive branches,
  must-not-delete guards in `MINIMAL-ENGINE` list) make 100%
  unreachable without gaming; whole-repo runs over 1,182 filling
  tests/30k lines cost hours of CI per PR to chase the last
  survived mutant in code nobody touched. Targeted per-phase
  mutation (practice 7) keeps the incident-killing value at
  10-20 CI-min.
- **Full TLA+ toolchain — REJECT** (lightweight state-table form
  adopted instead, practice 10). **Runtime shadow mode in `src/`
  — REJECT** (violates R8; `verify/` form adopted, practice 8).
  **SBOM/provenance now — DEFER, not reject**: adopt when a release
  consumer exists (practice 3).

## Acceptance additions to BLUEPRINT section 8 (style-matched, measurable)

15. **Probe noise:** every quality-gate probe report prints n
    replicas/arm, plateau-incidence, median delta, 95% CI; no
    single-replica `delta_eval` verdict exists in any phase
    evidence (grep of phase reports). Unresolvable == NO-SHIP.
16. **Pre-registration:** `prereg.md` (metric, threshold, n, seed,
    config sha) present and committed before the first gate run of
    every OpenSpec change; gate-number edits after first run exist
    only with an ADR in the same change.
17. **Property tests:** `pytest tests/test_properties.py
    tests/test_config_keys.py -q` green in `check`; all 45 shipped
    `configs/*.toml` round-trip or refuse by name; kernel
    properties check vs `verify/references/` numpy oracle with
    pinned `max_examples`.
18. **Supply chain:** `grep -rn 'uv add' .github/workflows/` empty;
    secrets job triggers on `pull_request:`; release notes carry
    `sha256sum dist/*`; branch protection probed
    `enforce_admins:true` with required fast+verify contexts;
    `.github/CODEOWNERS` present.
19. **Nightly ratchets:** perf/VRAM bracketed bench recorded
    nightly (`tok/s >= 0.95*baseline`, `peak <= 1.05*3.045 GiB`
    @191M/8192, `verify/bench/baselines.json`); CPU `make repro`
    double-run digests equal; GPU eager-vs-graph parity delta
    printed to the nightly artifact (recorded, trend-alarmed).

Skipped by design (add when measured): Atheris/coverage-guided
fuzzing (practice 9 uses Hypothesis strategies), SLSA provenance
(practice 3), mutation scoring beyond phase mutant sets
(practice 7). Upgrade paths are the gates above, not flags.

## Revision 2026-12-13: multi-H100 cluster target (MTS Cloud)

Owner decision: the engine will later run at MTS Cloud on several
H100 GPUs; local 1-2 consumer cards are dev only. Every verdict
below that rested on "excessive for 1-2 local cards" is superseded
and marked as such; the original sections above are NOT rewritten.
Local hardware context for the traces: RTX 5070 Ti + 5060 Ti, no
NVLink, PCIe P2P (`research/TWO-GPU-DDP.md:10`); none of the DDP
blockers below were measured away locally — the bench is NOT
MEASURED (`TWO-GPU-DDP.md:103-111,187-194`).

### R1. Superseded verdicts (cluster re-evaluation)

| practice | original verdict | cluster verdict | 1-line reason (cluster failure mode) |
|---|---|---|---|
| Chaos engineering | REJECT | **UN-REJECTED, narrowed: kill-one-rank + resume drills ADOPT** | Rank death mid-collective hangs the whole job (`TWO-GPU-DDP.md:22,27`); only a live kill drill proves timeout+resume, a test cannot. |
| TLA+ lifecycle (practice 10) | lightweight ADOPT-LATER, full REJECT | **Lightweight state-table + exhaustive sequence tests: ADOPT-NOW at cluster phase**; full-trainer TLA+ still REJECT | Lifecycle now includes rank join/die/resume + checkpoint barrier across ranks; exhaustive transition tests earn their keep, a second proof toolchain still does not (scale-independent cost reason). |
| Multi-replica probe statistics (practice 1) | ADOPT-NOW | **Confirmed, strengthened** | Replicas now run in parallel on disjoint GPU sets (cheap), but NCCL all-reduce order/atomics add a cross-rank variance term on top of the 1.480 single-card spread. |
| Perf/VRAM ratchet (practice 5) | ADOPT-LATER, single-GPU nightly | **ADOPT at cluster phase, per (world, topology, dtype) cell** | Scaling is the claim being bought: eager DDP must beat the graph-lane arithmetic (`TWO-GPU-DDP.md:126-134`: 1.44x graph gain, speedup <2) or multi-GPU is a loss; only a per-world ratchet sees it. |
| Determinism (practice 6) | ADOPT-LATER, CPU-bitwise + recorded GPU parity | **ADOPT: determinism-across-ranks gate added** | Ranks silently diverge via stochastic-rounding RNG desync (#10, `TWO-GPU-DDP.md:28`) and atomics (`:115-117`); replica checksum spread at eval boundaries is the only detector. |
| Total formalization (Lean trainer) | REJECT | **Still REJECT (scale-independent)** | Proof cost grows with IO/collective surface, not GPU count; drills + exhaustive lifecycle tests cover rank death better than proofs of a healthy step. Lean scope stays kernel math L1-L5. |
| Rust rewrite | REJECT | **Still REJECT (scale-independent)** | Losing torch autograd/custom_op counters hurts more, not less, when the bugs are rank-silent (#1-#3). Rust serve-loader plan unchanged. |
| 100% mutation mandate | REJECT | **Still REJECT (scale-independent)** | Equivalent mutants exist at any scale; targeted per-phase sets (practice 7) now extend to rank-uniformity mutants (drop scale-grad all-reduce, drop finite-flag all-reduce). |
| Runtime shadow in `src/` | REJECT (R8) | **Still REJECT in `src/`; `verify/` shadow ADOPT** | Scale-independent: R9 one-way arrow still works — shadow runs on rank0/replayed batches. |
| SBOM/provenance | ADOPT-LATER | **ADOPT at cluster phase (image/SHA pinning)** | Rental/cluster reproducibility is now real: runbook pins sibling SHAs by hand (`tools/rent_bench/RUNBOOK.md:55-69`); a cluster run must journal image digest + sibling SHAs, not prose. |

### R2. Cluster-only practices (new, in scope)

(C1) **Distributed-training correctness gates.** Defect class:
ranks looking synced while training on diverged replicas. All
verified in `research/TWO-GPU-DDP.md` section 1: (#1, C) `model.loss`
bypasses `nn.Module.__call__` (`train/step.py:122`), reducer hooks
never fire, grads never all-reduced (`:19`); (#2, C) ternary scale
grads assigned after backward outside autograd
(`model/quant.py:458-509`, called `train/step.py:135`), never
averaged, scales drift per rank and loss silently diverges (`:20`);
(#3, C) finite guard is rank-local (`train/step.py:165-177`), one
rank skips `optimizer.step()`, AdamW8bit stochastic-rounding draws
desync permanently, no hang, no error (`:21`). Also #12 (clip reads
local scale grads until #2 fixed inside the step, `:30`), #8
(stateful `balance_bias` diverges per rank for experts>1, `:26`),
#11 (`find_unused_parameters` cost of the E=1 shortcut, `:29`).
Gates (exact): unit test that loss routes through a wrapper so
hooks fire; per-rank scale-grad sync check distinguishing grads
per rank (spec'd at `TWO-GPU-DDP.md:160-162`); rank-uniform NaN:
finite flag all-reduce (MIN) before any skip/step branch; clip
ordering scale-sync -> PerParamClip -> global clip. Parity gate:
token-matched single-vs-dual arm (bench confound: step-matched
dual sees 2x tokens, `TWO-GPU-DDP.md:83-87`); bench tolerance
`|delta eval_loss| <= 0.05` counts as parity under iid windows
(`:78-81`), and windows are statistically comparable, **not
bitwise** (`#14`, `:32`: rank r reads `step*W+r`, disjoint draws).
Cost (source's own estimate): proper src impl ~half-day to a day
incl. tests (`TWO-GPU-DDP.md:139-145`: step wrapper + 2 collectives
~40 LOC, trainer rank0/window/refusals ~60 LOC). Phase: 1
(zero-sync rewrites the same step/trainer files; fold C1 into its
gates, do not race it).

(C2) **Sharded checkpoint + resume-equivalence gate.** Defect
class: checkpoint written by the wrong rank set, unloadable or
silently prefixed. Verified: every rank writes a full checkpoint
per cadence (2x IO/fsync, per-rank RNG in payload) and a wrapped
model gains `module.`/`inner.` prefixes that no longer load into
the raw model (`TWO-GPU-DDP.md:25`); fix is rank0 saves the raw
model (`:156-158`). At several H100s rank0-full may still fit
(191M/600M class) — decide by measured checkpoint bytes vs node
disk/network, not by fashion; sharding (per-rank shards + manifest
with per-shard SHA256) only when rank0 write time breaks
`ckpt_every` cadence. Gate (exact, source's test at `:157-159`):
2-rank 5-step run resumes single-GPU and matches the uninterrupted
run's next-step loss within stated tolerance; plus resume with
changed world size refuses or matches per the stated contract —
never mangles keys. Phase: 4 (module split) with the gate live
from Phase 1 in rank0-raw form.

(C3) **Kill-one-rank drill (narrowed chaos).** Defect class: rank
death mid-run — collective hang, partial checkpoint, or silent
continuation on W-1 replicas. Verified exposure: per-rank
`counters.check()` can raise on one rank only and hang the others
at the next collective (`TWO-GPU-DDP.md:27`); the finite-guard
desync (#3) shows the silent-continuation shape. Drill spec
(`verify/cluster_drills/`): torchrun world W>=2, `kill -9` a
non-zero rank at a journalled step; pass = job aborts within a
bounded collective timeout (no indefinite hang), last checkpoint
loads, resume reaches the drilled step+1 with loss within the
practice-1 tolerance band. Run pre-release and at topology change,
not per-PR. Cost: 1-2 days harness on top of C1; GPU-minutes per
drill, mostly idle-wait. Phase: new cluster phase (below).

(C4) **Collective-bandwidth probe as pre-flight.** Defect class:
paying H100 prices for a fabric that cannot feed the step.
Instrumentation exists: `tools/rent_bench/probe_gpu.py` +
`bench_throughput.py` (`RUNBOOK.md:109-129`: SM count verdict,
bf16/fp8 GEMM, triad BW; expected full H100 SXM=144 SMs /
PCIe=114 SMs, MIG ≤30 SMs, `RUNBOOK.md:121-125`). Extend with an
all-reduce timing probe at the real grad payload (191M params
~0.4-0.8 GB/step, tens of ms on PCIe against a ~180 ms step,
`TWO-GPU-DDP.md:98-100` — H100/NVLink numbers UNMEASURED, do not
transplant). Pre-flight gate: startup probe prints per-link BW +
chosen plan (C5); run refuses (by name) if measured all-reduce
time/step exceeds a pre-registered fraction (set from the first
rent_bench day, per practice 2) of step time. Cost: 0.5-1 day
extending rent_bench; rental day itself budgeted ~45 min
(`RUNBOOK.md:188-197`). Phase: cluster phase + every new node type.

(C5) **Topology-adaptive parallelism selection at startup.**
Defect class: assuming NVLink/ homogeneity that the rented node
does not have. Verified shapes: local = PCIe, heterogeneous tiers
(equal tokens => step time = slowest card `TWO-GPU-DDP.md:94-97`;
unequal-docs arm `5,3` removes sync-to-slowest waste `:100-101`);
H100 == PCIe (114 SM) vs SXM NVLink (144 SM) vs MIG slice
(`RUNBOOK.md:123-124`); DDP v1 must run eager because graph replay
carries no collectives (`TWO-GPU-DDP.md:22`, `graph.py:444-458`),
so the selection must compare projected eager-DDP tok/s vs
graph-lanes tok/s with the 1.44x graph factor (`:126-134`) and
**refuse multi-rank loudly** when lanes win — two lanes is a
legitimate topology outcome, not a failure to parallelize.
Selection inputs are measured (C4 probe: SM count, per-link BW,
per-rank speed ratio -> unequal-docs weights), never config
assumptions; output is journalled (world, topology, weights, plan)
before step 0. Cost: selection logic + journal contract 1-2 days,
mostly measurement code reusing C4. Phase: cluster phase;
per-rank device resolution (`cuda:{LOCAL_RANK}`, `:151-152`) and
per-device gpulock (`:149-150`, global lock kills rank 1 today,
`:23`) are its Phase-1 prerequisites.

(C6) **Multi-rank journal aggregation contract.** Defect class:
every rank appending the same `run.jsonl` (duplicate steps,
interleaved loads, `TWO-GPU-DDP.md:24`) and rank0-local numbers
read as world numbers: `tok_s` divides per-rank tokens by step
time and under-reads ~world (`:27`, `trainer.py:696`), `fwd`/`bwd`
count per-rank tokens (`step.py:182-183`). Contract: rank0-only
journal writes; per-rank fields labelled per-rank; aggregate
`tok_s *= world` (or explicit `tok_s_world`); counters
all-reduced (SUM) at eval boundaries **before** `check()` so
`MissingReport` is rank-uniform (fixes the `:27` hang leg);
gate/eval compute deduplicated or explicitly per-rank-costed
(`:33`). Gate: 2-rank journal schema test — exactly one step line
per step, `tok_s` aggregate reconciles with wall-clock tokens,
counter snapshot totals = sum over ranks. Cost: folded into C1's
trainer changes (~60 LOC bucket, `TWO-GPU-DDP.md:144-148`), +0.5
day tests. Phase: 1 with C1.

Determinism-across-ranks (R1 row) gate, concretely: replica
checksum exchange at eval boundaries, `replica_reldiff` must stay
at bf16-ulp noise (`TWO-GPU-DDP.md:113-117`; bitwise 0.0
unreachable due to atomics + stochastic rounding). Fix side:
seed stochastic rounding per (step, parameter) (`:153-155`) so
rank RNG-consumption differences cannot drift params (#10).

### R3. H100 sm90 FP8 vs consumer FP4: single-path ruling needed

Facts: H100 (sm90) has FP8 tensor cores (`RUNBOOK.md:127`: fp8 GEMM
~2x bf16 peak) and **no FP4 tensor cores**; the consumer FP4 path
(measured 483 TFLOP/s fwd, `ENGINE-V3-BLUEPRINT.md:356`) is a
Blackwell-class feature. Blueprint section 4.3 already carries FP8
as PENDING with its deciding measurement (`:384`: micro-bench +
parity + >=1.15x whole-step gate). Dispatch shape under R8
(single-path, no runtime flags/env switches in `src/`,
`ENGINE-V3-BLUEPRINT.md:161-167,279-285`): the narrow reading
claims cover via the one allowlisted startup device-selection
boundary (R8 patterns exempt that boundary per line,
`ENGINE-V3-BLUEPRINT.md:318`): a capability probe
(`get_device_capability`/SM count, cf. `probe_gpu.py`) runs once at
startup, and the resulting dtype policy is **compiled into the
build** (static dtypes/shapes, captured graph) — never branched on
per step, never env-overridable, journalled with the run identity.
Honest assessment: that is still two GEMM implementations alive in
one codebase (FP8-sm90 fwd/dx/dw + FP4-consumer), which is exactly
what R8 exists to prevent by drift. This doc therefore flags it as
**a RULE AMENDMENT NEEDING OWNER DECISION**, recommended text:
"R8 exception: startup capability dispatch, build-time only,
allowlisted boundary file, both paths parity-gated vs
`verify/references/` (incl. dx-under-graph refusal retest — FP4 dx
is refused under graph today, `ENGINE-V3-BLUEPRINT.md:357`, and
collectives already force eager DDP, C5), picked path journalled
in `run.jsonl` start record." If the owner declines the amendment,
the compliant fallback is: H100 deployment builds the bf16-dense
GEMM path (already the dx form, blueprint section 4.2) and FP8
stays in `sandbox/` returning by replacement change — slower, but
single-path. Either way, no runtime `*_mode` switch is added; a
silent capability branch in `src/` without the amendment would be
an R8 violation, however convenient.

### R4. Repriced Top-5 for the cluster target

| # | practice | phase | cost (agent-h) | cumulative |
|---|---|---|---:|---:|
| 1 | C1+C6 distributed correctness gates (all-reduce parity incl. ternary scale-grads, rank-uniform NaN/counters, rank0 journal contract) | 1 (folded into zero-sync gates) | 8-16 | 8-16 |
| 2 | probe-noise protocol + pre-register/ADR (practices 1-2; replicas parallel across GPU sets) | 0 | 3-5 | 11-21 |
| 3 | kill-one-rank drill + lifecycle state-table tests (C3 + practice 10-light) | cluster | 12-24 | 23-45 |
| 4 | sharded/rank0 checkpoint + resume-equivalence gate (C2) | 1 (rank0-raw) -> 4/cluster (sharded if sized so) | 12-20 | 35-65 |
| 5 | collective pre-flight + topology selection + per-world perf ratchet (C4+C5+practice 5) | cluster | 12-20 | 47-85 |

Phase map: blueprint phases 0-4 unchanged; new **cluster phase**
after Phase 1 (C1/C6 land inside Phase 1 because both rewrite
`train/step.py`+`trainer.py`) and closing after Phase 4 (C2
world-change resume, C3 drills, C5 selection). Phase 2 gains the
`step*W+rank` sharding rule (`TWO-GPU-DDP.md:32`); Phase 3 gains
the FP8-sm90 parity work and the collectives-outside-capture
decision (eager DDP vs compile-collectives, `:22,133-138`).
Supply-chain subset (practice 3) stays Phase 0 and is not in the
top-5 only because C1 kills silent wrong-training first; its
cluster extension (journalled image digest + sibling SHAs) rides
#5's pre-flight.

Still rejected, with scale-independent reasons: total Lean
trainer (proof cost tracks IO surface, drills cover death better);
Rust trainer rewrite (autograd/counter loss worsens rank-silence);
100% mutation mandate (equivalent mutants at any scale); full
TLA+ for the whole trainer (second toolchain vs exhaustive tests,
defer a small membership spec only if elastic membership ships);
runtime shadow/`*_mode` in `src/` (R8, `verify/` form suffices).

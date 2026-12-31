# MTS-H100-ENGINE: engine target design for MTS Cloud multi-H100

Date: 2026-12-13. Docs only; no code edits, no runs, no commit. Reads/greps
and tool inventory only.

Owner directive (2026-12-13): the engine later runs at MTS Cloud on several
H100 GPUs; design it ideal for that target. Local consumer cards (RTX 5070 Ti
sm120 + RTX 5060 Ti) are dev only. Standing rules still bind: single-path in
engine, FP4-first hierarchy, zero-sync per step, ≤6800 src lines
(`research/ENGINE-V3-BLUEPRINT.md`), OpenSpec+Lean per kernel op,
`verify/` external.

Inputs read this session (all on disk in `research/`): `ENGINE-V3-BLUEPRINT.md`,
`TWO-GPU-DDP.md`, `CHEAP3B.md`, `DEEPSEEK-STACK.md`, `VRAM-TIERS.md`,
`VRAM-LEAN.md`, `ARCH-BEST.md`, `SPARSE-35B.md`, `ENGINE-COMPILE.md`;
`tools/rent_bench/{RUNBOOK.md,probe_gpu.py,bench_throughput.py}`;
`tools/phase1_bench.py`; current `src/` sites cited inline. PR stack on
GitHub per manager: PR0 #6, PR1 #5 (already landed there; not re-verified
here).

Labels: **MEASURED** (repo anchor), **REPORTED-BY-OWNER** (unverified),
**ASSUMED/ESTIMATE** (stated input + arithmetic), **UNKNOWN** (probe in §1
resolves it; nothing invented).

## 0. Objective hierarchy and acceptance criteria (owner 2026-12-13)

Inserted here, near the top, by owner amendment of 2026-12-13; §8 restates
the blocking rule inside the phased plan. Priority, highest first:

1. **Best architecturally.**
2. **Most reliable.**
3. **Fastest.**

Conflict rule: speed is never bought by skipping parity, determinism, or
resume checks. Any architecture or reliability gate failure in a phase
blocks that phase's exit and blocks every speed claim for that phase (§8).

### 0.1 Architecture criteria (measurable)

| criterion | gate (exact) |
|---|---|
| Src size ≤ 6,800 code lines | MINIMAL-ENGINE counter (non-blank, non-comment-only `*.py` under `src/`, `ENGINE-V3-BLUEPRINT.md:54-56`); command form: `awk -F: '{s+=$2} END {print s}' <(grep -r --include='*.py' -cv -e '^[[:space:]]*$' -e '^[[:space:]]*#' src)` must print ≤ 6800 (the durable counter script lands in blueprint Phase 4, `ENGINE-V3-BLUEPRINT.md:556`); per-package budgets `core` 1000 + `data` 650 + `model` 2200 + `kernel` 1200 + `train` 1300 + `serve` 450 (`ENGINE-V3-BLUEPRINT.md:61-69`) |
| Module census | exactly 6 engine packages (`core/data/model/kernel/train/serve`); `verify/`, `sandbox/`, `research/` imported by nothing in `src/` (import-boundary test, `ENGINE-V3-BLUEPRINT.md:43-50`) |
| Single-path grep gate | 0 hits in `src/` for the R8 patterns (`ENGINE-V3-BLUEPRINT.md:316-320`) extended with `legacy\|fallback` and any `*_mode\s*=` assignment outside the allowlist below; run as part of `verify/sync_gate.py` on every rank's tree (same tree) |
| Capability-dispatch allowlist (the one exception) | exactly one file, `src/dormouse_train/core/caps.py`, may name a backend (`fp8`/`fp4`/`bf16` kernel binding, §4) and may read device capability; it must be called once at startup before first step, must not be callable mid-step, and every allowlisted line carries `# caps-allow: startup dispatch`. No other file may contain `caps-allow`. Topology dispatch (§2) lives in the same startup path (process-group size from launch env), never as an op variant |
| Replace-in-place + delete-old | every engine behavior change is an OpenSpec change that deletes the old implementation in the same change (`ENGINE-V3-BLUEPRINT.md:163-167`); archive only with tasks done + evidence + 2-verifier gate (`ENGINE-V3-BLUEPRINT.md:436-438`) |

### 0.2 Reliability criteria (measurable)

| criterion | gate (exact) |
|---|---|
| Resume equivalence | **Chosen tolerance: bitwise shard equality at restore + ≤1e-6 relative loss divergence over the first 10 steps after resume; ≤0.02 absolute paired-loss delta over 200 steps as the long-horizon bound.** Justification from evidence: bitwise *long-horizon* equality is unreachable by construction — two identical eager runs diverge through capacity-dispatch atomics and stochastic rounding (`TWO-GPU-DDP.md:113-117`), and DDP syncs grads not params (`TWO-GPU-DDP.md:28`). But at the resume instant the restored state must be bitwise identical (hash check, below), and with per-(step,parameter) seeded rounding (§3) the short-horizon loss path is deterministic until chaotic amplification; 1e-6 rel over 10 steps catches RNG/data desync while it is still attributable. The 200-step 0.02 bound is the blueprint's existing paired-trajectory gate (`ENGINE-V3-BLUEPRINT.md:180-183`) |
| Sharded-checkpoint integrity | manifest lists every shard file with SHA-256; resume refuses (`LoudError`) on any missing shard, hash mismatch, or manifest/step mismatch across ranks (§5); atomic commit by rename of a completed manifest (existing pattern `train/checkpoint.py:212-251`) |
| Kill-one-rank drill | pass = heartbeat detects the dead rank within the stated timeout, all surviving ranks abort with `LoudError` (never step on silently, §5), journal accounts for every step up to the last committed checkpoint, and resume from that checkpoint passes the resume-equivalence gate above. A drill that "continues on N−1 ranks" is a FAIL by definition (§5 elastic rule) |
| Journal completeness | per-rank journals + merged index (§5): every (rank, step) pair accounted exactly once or `LoudError` at merge; boundary-only host reads preserved per rank (R5, `ENGINE-V3-BLUEPRINT.md:273-276`) |
| Parity / determinism | `verify/parity/` green per op (bitwise where spec'd, else stated tolerance; runner refuses without `TOLERANCE:`, `ENGINE-V3-BLUEPRINT.md:337-342`); OpenSpec+Lean per kernel op (§5.1 of blueprint: L1–L5 statements + runtime mirrors) |

### 0.3 Speed criteria (measurable, last priority)

| criterion | gate (exact) |
|---|---|
| Per-device-class tok/s | measured only, never peak-substituted: local dev cards via `uv run python tools/phase1_bench.py --steps 200 --device cuda:<i>` (refuses when foreign processes hold >2 GiB, `tools/phase1_bench.py:1-11`; median steady-state from journal steps ≥20, `tools/rent_bench/RUNBOOK.md:154-163` shape); H100 classes via rent_bench probe+bench+200-step trainer leg (§1) |
| Scaling efficiency | ≥70% at N=4 vs the 1×H100 **same-mode** measured baseline (§2 justifies the number and adds a graph-baseline guard) |
| Zero-sync per step | structural gate unchanged on every rank: `verify/sync_gate.py` 0 hits in hot files (§3.2 patterns, `ENGINE-V3-BLUEPRINT.md:312-324`); collectives in §3 are device ops with device-tensor decisions, not host syncs |
| Booked gains | estimates labelled ESTIMATE, never summed on top of measured kernel wins (`ENGINE-V3-BLUEPRINT.md:25-26`) |

## 1. Topology scenarios + Gate 0 measurement

MTS unknowns, each marked with the probe that resolves it. Nothing about
MTS price, topology, or slice duty below is verified; the only price input
in-repo is REPORTED-BY-OWNER: 30 BYN/day per 4GB slice, linear
(`CHEAP3B.md:46,117-119`; `VRAM-TIERS.md:10-11`). Tier ladder 4/5/8/10/40/80
GB is brief-given only; no repo file lists MTS packages/vCPU per tier, and
16/20GB tiers are absent from that list, so needs in (10GB, 40GB] round UP
to 40GB (`VRAM-TIERS.md:12,65`). Verify against the MTS rules PDF before
any purchase.

### 1.1 Unknowns → probes → thresholds

Run on one rented VM per tier under test (4GB first; 40/80GB for the
full-die scenario). Existing kit: `tools/rent_bench/probe_gpu.py`,
`tools/rent_bench/bench_throughput.py`, `tools/rent_bench/RUNBOOK.md:109-186`.

| # | UNKNOWN | Probe (exact command) | Decision threshold → strategy |
|---|---|---|---|
| T1 | GPU model + SM count (full die vs MIG vs partial) | `.venv/bin/python tools/rent_bench/probe_gpu.py --out probe_results.json` (`RUNBOOK.md:114`); reads `multi_processor_count`, CC, VRAM, clocks (`probe_gpu.py:69-91`) | SM ≥100 → full-chip time-sliced (SXM=144, PCIe=114, `RUNBOOK.md:123`); SM ≤30 → MIG slice (SMs ∝ slice, `RUNBOOK.md:124`); 30–100 → PARTIAL, interpolate and recheck vendor docs (`RUNBOOK.md:125`). MIG ⇒ per-VM replica only (§2); time-sliced ⇒ duty probe T3 decides |
| T2 | GPUs per VM (1? 2? 8-node?) and packages per tier | `nvidia-smi -L; nvidia-smi --query-gpu=name,memory.total --format=csv` on the VM; MTS checkout quote for tiers 4/5/8/10/40/80 (written terms, `CHEAP3B.md:304-305`) | 1 GPU/VM ⇒ one run = one VM at tier VRAM (`VRAM-TIERS.md:95-97`); ≥2/VM ⇒ intra-VM DDP/FSDP candidates (§2) |
| T3 | Slice duty (time-slice co-tenancy) | `bench_throughput.py` bf16+fp8 GEMM and triad BW (`RUNBOOK.md:115`), repeated at ≥2 hours; trainer 200-step median tok/s (`RUNBOOK.md:150-163`, skip first 20 steps) | RUNBOOK bars (`RUNBOOK.md:176-186`): trainer ≥35,000 tok/s → arbitrage real at 4 vRam price; 15,000–25,000 → MIG-like, comparable to local 5070 Ti, no arbitrage; <10,000 → reject tier. SM≥100 + <10k = heavy co-tenancy → retest another hour before concluding (`RUNBOOK.md:184-185`). CHEAP3B pass bar: ≥150 TFLOP/s/slice sustained prices scenario (i); 43–150 reprice by measured rate; <43 kills MTS vs rented (`CHEAP3B.md:306-308`) |
| T4 | NVLink intra-VM? | `nvidia-smi topo -m` (look for `NVL` links vs `SYS`/`PHB`); cross-check `nvidia-smi nvlink --status` where supported | NVLink present ⇒ FSDP/EP sharding becomes credible (§2); absent ⇒ replica/staged only |
| T5 | Inter-VM fabric (PCIe/RDMA/NCCL path; can slice VMs pool at all?) | absence of evidence is the current state: no repo file mentions any interconnect (`VRAM-TIERS.md:97`); probe = rent 2 VMs, run the 2-rank probes T6/T7 across them | No fast path ⇒ pooling separate slice VMs does NOT sum VRAM; N slices = N independent runs (`VRAM-TIERS.md:95-99`). Any measured cross-VM NCCL path reopens §2 per its bandwidth (T6) |
| T6 | NCCL allreduce bandwidth at 2 ranks (intra- and inter-VM) | `torchrun --nproc_per_node=2 --master_port=29517 <2-rank allreduce bench>` (design probe: `dist.all_reduce` on escalating sizes 1MB→1GB, report GB/s; bench script TODO in Gate 0, not in engine `src/`); intra-VM: both ranks on one VM; inter-VM: one rank per VM via `mpirun`/`torchrun --nnodes=2` | ≥100 GB/s effective ⇒ DDP allreduce negligible at our grad sizes (§2); 10–100 GB/s ⇒ DDP with overlap, FSDP only if per-step shard traffic fits; <10 GB/s ⇒ no sharding across that boundary, replica or staged-parallel only |
| T7 | P2P latency + bandwidth (intra-VM pair) | `torchrun --nproc_per_node=2 <ping-pong probe>` (design probe: bidirectional `send/recv` of 4KB and 256MB payloads, report µs and GB/s); local PCIe P2P is UNKNOWN today (`DEEPSEEK-STACK.md:193-194,405`) | Latency <20 µs and BW ≥20 GB/s ⇒ per-step collectives outside capture (§3) cost <1% of step; worse ⇒ reduce collective frequency is NOT an option (correctness), so topology must change (fewer, bigger steps is a config decision, §2) |
| T8 | MIG vs vGPU time-slice vs full die (mechanism) | T1 SM count + `nvidia-smi mig -l` (MIG profiles listed?) + `nvidia-smi -q -d PERFORMANCE` throttle/clock stability over the bench hour | MIG ⇒ SMs and BW scale ∝ slice (`RUNBOOK.md:124`), price linearly, no arbitrage; vGPU time-slice ⇒ full SM count, duty from T3; full die ⇒ 80GB tier pricing applies (§7) |
| T9 | VRAM tier pricing linearity (4/5/8/10/40/80GB) | written MTS quote per tier (Gate 0 deliverable); current state REPORTED-BY-OWNER 30 BYN/day/4GB linear (`CHEAP3B.md:117-119`), 8GB=60 brief-given, rest extrapolated (`VRAM-TIERS.md:11,45`) | linear ⇒ cost model §7 as written; any cliff (e.g. 40GB priced >linear, or a real 16GB tier) reprices §7 and may move 3B-economy off the 40GB tier (`VRAM-TIERS.md:65`) |
| T10 | vCPU/RAM/SSD + volume path per tier (data staging, §6) | `nproc; free -g; df -h; lsblk; findmnt` on the VM; sequential read/write probe on the data volume (design probe: `dd`-class timing, reported GB/s) | Host RAM binds the 35B staged form (52.5 GiB host side, `VRAM-LEAN.md:210-213`); volume BW binds shard streaming (§6) |

Gate 0 exit: T1–T10 measured and written (probe JSON + `nvidia-smi` dumps
copied home per `RUNBOOK.md:168-174`), thresholds above applied, and the
§2 strategy row selected per model class. Budget for the probe itself:
1-day rent, 6 slices × 180 BYN ≈ $60 ASSUMED FX (`CHEAP3B.md:289-295`), or
a single-slice 30 BYN probe for per-slice TFLOP/s alone (`CHEAP3B.md:292-293`).
No spend above $100 before Gate 0 + the MOE3B isoFLOP pilot
(`CHEAP3B.md:297-321`).

## 2. Parallelism architecture

Evidence base: the TWO-GPU-DDP audit (consumer PCIe, no NVLink) found the
trainer needs only a bench-sized set of fixes for pretrain DDP
(`TWO-GPU-DDP.md:124-125`), but DDP v1 must switch `cuda_graph` off because
collectives cannot live inside a captured replay (`TWO-GPU-DDP.md:22`), and
even healthy eager scaling then loses to graph lanes (§4 verdict,
`TWO-GPU-DDP.md:126-138`). DeepSeek fleet machinery is rejected at our
scale/topology: DualPipe (no bubble at PP=1, needs PP16-class staging,
`DEEPSEEK-STACK.md:160-174`), DeepEP/EPLB (VERIFIED requirements: Hopper+,
NVLink intranode + RDMA internode, `DEEPSEEK-STACK.md:187-194,342-346`),
PD disaggregation (fleet SLO rationale; KV transfer on PCIe costs more
than co-location, `DEEPSEEK-STACK.md:210-227`). Tensor/pipeline parallelism
is rejected for the same reason VRAM-TIERS gives: without a demonstrated
fast interconnect, sharding optimizer state across VMs is not credible at
training step times (`VRAM-TIERS.md:97`).

### 2.1 Picks per model class

| class | pick | reason (tied to evidence) |
|---|---|---|
| Dense 600M (first) | **DDP replica** across whatever GPUs one VM/node exposes; 1 GPU = same code, world=1. FSDP rejected: 600M current-stack need 6.15 GiB (`VRAM-TIERS.md:52`) fits even an 8GB tier, so sharding buys nothing and pays collective traffic | Full replica fits trivially (`TWO-GPU-DDP.md:35` at 191M; 600M same shape ×3). DDP bench path is proven bench-sized (`TWO-GPU-DDP.md:44-66`). DeepEP/DualPipe N/A (`DEEPSEEK-STACK.md:342-347`) |
| Sparse ≤3B total / ~116M active (MOE3B shape: 2,876,467,413 total / 116,060,565 active incl. embed, `CHEAP3B.md:44`) | **DDP replica if it fits one device; else staged shards as independent parallel runs.** Monolithic need 23.05 GiB current / 9.66 GiB economy-EST (`VRAM-TIERS.md:58-60`) ⇒ fits a 40GB tier (or 8GB under Tier-2 ESTIMATE) on one H100 ⇒ DDP. Expert-parallel rejected until Gate 0 proves NVLink+RDMA (T4/T6) and the isoFLOP pilot passes; DeepEP requirements break at our topology (`DEEPSEEK-STACK.md:187-194`). If no single tier fits and no interconnect exists, fall back to staged expert shards (`CHEAP3B.md:218-265`, `VRAM-TIERS.md:71-80`): each shard an independent 4GB-VM run, Stage A/C serial | State is by total params; sparsity changes FLOPs/token, not VRAM (`VRAM-TIERS.md:67`). Routed-MoE replicas diverge under DDP via `balance_bias` unless E=1 (`TWO-GPU-DDP.md:26`) — sparse pick is conditional on the aux-loss-free bias discipline + entropy/dropped gates (`DEEPSEEK-STACK.md:82-105`; blueprint §6 router gate `ENGINE-V3-BLUEPRINT.md:502`) and on the pilot gate: MoE BPB ≤ dense+0.01 at equal FLOPs (`CHEAP3B.md:299-303`) |
| Future 35B (~3B active) | **Staged training (SPARSE-35B protocol) as the only pick today; FSDP/EP reconsidered only if Gate 0 proves an NVLink node with ≥100 GB/s allreduce (T4+T6).** Monolithic 35B: 259.1 GiB static current, no tier fits; Tier-2-packed host side ≈52.5 GiB (`VRAM-LEAN.md:210-213`). Staged worst stage 10.70 GiB fits a 16GB card (`SPARSE-35B.md:15`); on MTS decimal tiers Stage B needs the 40GB tier current / 10GB economy / 8GB Tier-2 (`VRAM-TIERS.md:86-89`) | Joint 35B is infeasible by an order of magnitude on memory (`SPARSE-35B.md:140-156`); staging buys VRAM feasibility at zero FLOP savings (`CHEAP3B.md:261-265`). DualPipe/DeepEP verdicts above apply unchanged (`DEEPSEEK-STACK.md:160-194`) |

### 2.2 Elasticity: one code path, 1 GPU → N GPUs

Same engine code runs at world=1…N by **startup topology dispatch only**:
the launcher (torchrun env / MTS VM count from Gate 0) resolves
`world_size`, per-rank device, and process group once, in `core/caps.py`'s
startup path (§0.1 allowlist), before the first step. The step composition
(`compiled_step`, blueprint §1.2) is identical at every world size; the
collective points in §3 are structural and always present — at world=1 the
process group is a singleton and the collectives are identity operations
on the same device tensors, not a different code path.

Single-path compliance: blueprint R8 bans runtime mode switches and
duplicate implementations (`ENGINE-V3-BLUEPRINT.md:163-167`), and already
permits build-time structural choice (layer pattern, FFN kind chosen at
build time, `ENGINE-V3-BLUEPRINT.md:207-225`). Topology dispatch is the
same class as build-time pattern choice, with one honest amendment owed in
OpenSpec: *process-group size and device count are startup topology, not
op variants; op implementations are identical at every world size.* If
review rejects that reading, the fallback is a named amendment to R8 in
the cluster OpenSpec change (§8) — not a silent branch. The `caps.py`
allowlist (§0.1) is where both capability and topology dispatch live, so
the grep gate stays 0 in all other files.

### 2.3 Scaling-efficiency gate (≥70% at N=4)

Gate: `agg_tok_s(N=4) / tok_s(1×H100, same engine, same mode) ≥ 0.70`,
measured with the §1 trainer leg on the target tier (not assumed).

Justification: DDP with collectives outside capture (§3) keeps the graph
speedup in fwd/bwd, so the same-mode baseline is the graph 1×H100 number.
70% at N=4 = 2.8× vs 1×; against the TWO-GPU-DDP warning that eager DDP
needs ~1.44× eager scaling just to match one graph card and ~2.9× to match
two graph lanes (`TWO-GPU-DDP.md:127-131`), 2.8× same-mode clears the
one-card bar with margin and is honestly below the four-independent-lanes
bar (4×) — which is why the absolute guard also applies: **N=4 aggregate
must additionally exceed 1× graph tok/s × 1.44** (the measured graph-over-
eager factor, `GRAPH-1.44` via `TWO-GPU-DDP.md:91-93`), i.e. multigpu must
beat what one good card already does under the incumbent production mode,
or the phase reports "two lanes win" and ships world=1. Under the §0
hierarchy the efficiency number is a speed claim: it counts only if every
architecture/reliability gate in §0.1–0.2 is green in the same run.

## 3. Distributed correctness (P0 fixes from the audit)

Each row: current state with file:line, design, gate test. Severity from
`TWO-GPU-DDP.md:17-36` (C = silently wrong training).

| # | fix | current state | design | gate test |
|---|---|---|---|---|
| C1 | Loss allreduce: route loss through an `nn.Module` wrapper so DDP reducer hooks fire | `model.loss(x, y)` called directly, bypassing `__call__` (`train/step.py:122` per `TWO-GPU-DDP.md:19`; current call site `train/step.py:133`) | `LossWrapper.forward` calls `inner.loss` (bench form, `TWO-GPU-DDP.md:48-49`); wrapper exists at every world size (identity at world=1, §2.2) | 2-rank unit: deliberately different per-rank batches → grads equal the hand-computed leave-one-out mean; replica checksum after N steps at bf16 ulp level (`TWO-GPU-DDP.md:160-162`) |
| C2 | Ternary scale-grad allreduce (hand collective between `scale_grads` and clip) | scale grads assigned post-backward outside autograd (`model/quant.py:458-509` at audit; current `model/quant.py:489,534,538`), called after backward (`TWO-GPU-DDP.md:20`); global clip is correct only after this sync (`TWO-GPU-DDP.md:30`) | Flatten scale grads, allreduce-mean, unflatten — bench form (`TWO-GPU-DDP.md:50-51`) — placed inside `train_step` between `scale_grads` and `PerParamClip`; a device collective, no host sync | Unit: per-rank distinct scale grads → synced grads equal analytic mean; scale values identical across ranks after K steps (checksum) |
| C3 | Rank-uniform finite/NaN decision: ONE allreduce, abort-or-step together | finite guard is rank-local, skips `optimizer.step()` on one rank only (`TWO-GPU-DDP.md:21`; current device-flag path `train/step.py:51-62,165-189`) | Allreduce MIN on the per-rank finite flag into a **device tensor**; the existing device finite-mask arithmetic (`train/step.py:180-189`: zero non-finite grads, scale by 1-or-0) consumes the synced flag with no host branch. Host `bool()` read (`train/step.py:165`) survives only in the eager oracle under `verify/` | Fault-injection test: poison one rank's batch → both ranks skip the step identically (AdamW8bit counts stay in lockstep); journal records the synced decision |
| C4 | Graph-replay collective ban: no collectives inside a captured graph | `GraphStep` captures fwd+bwd+clip into one replay (`train/graph.py:444-458` per audit); replay runs kernels only, no reducer hooks (`TWO-GPU-DDP.md:22`) | **Choice: eager-sync phase between captured fwd/bwd replay and the optimizer step.** Captured body = H2D + zero_grad + fwd + bwd (static buffers); outside capture, in order: C2 scale allreduce, C1 grad allreduce, C3 flag allreduce (all device collectives), clip epilogue on synced grads, optimizer step (already eager for AdamW8bit: state rebinding + SR cannot be captured, `ENGINE-COMPILE.md:54-63`). This preserves the measured graph win in fwd/bwd (1.44× over eager is fwd/bwd-bound, `ENGINE-COMPILE.md:24-27`) instead of the audit's DDP-v1 graph-off fallback. Zero-sync preserved: every decision is a device tensor; host reads stay boundary-only | Capture-safety test: graph replay with world=2 produces grads bitwise-equal (same seed/order) to the eager-sync reference composition; any collective appearing in the capture trace = FAIL |
| C5 | Per-device gpulock (remove the single global claim) | one global lock file refuses a second rank (`train/gpulock.py:30,114-136` per audit; claim `train/gpulock.py:114-131`, `DORMOUSE_ALLOW_SHARED` bypass at `:122`) | Per-device claim files keyed by device UUID, or rank0 claims naming the whole world (§4 item 3 of audit fix list, `TWO-GPU-DDP.md:149-150`); bench env bypass is not shippable | 2-rank launch test: both ranks claim their devices, no refusal, no shared-file corruption; a second foreign trainer on the same device still refuses |
| C6 | Rank0-only journal + checkpoint, sharded write (§5) | every rank opens the same `run.jsonl` (`train/trainer.py:263` at audit; current `train/trainer.py:273,332-335`); checkpoint not rank-guarded, prefix risk (`train/checkpoint.py:186-211` at audit) | Rank0 owns the canonical journal; other ranks write per-rank journals merged per §5. Checkpoint: raw model saved by rank0 (unprefixed `param_names`, `train/checkpoint.py:197`), sharded per §5 | 2-rank 5-step resume test: resumed run's next-step loss within §0.2 tolerance of uninterrupted (`TWO-GPU-DDP.md:157-159`); journal has no duplicate steps |
| C7 | Seeded stochastic rounding per (step, parameter) | AdamW8bit draws from the global CUDA RNG (`optim/eightbit.py:83,476` per audit); any consumption difference = permanent drift (`TWO-GPU-DDP.md:28`) | Counter-based Philox keyed by (step, parameter index) on device (R6 form, `ENGINE-V3-BLUEPRINT.md:277-279`); identical across ranks by construction, independent of forward draws | Unit: two ranks with deliberately different forward RNG consumption → identical rounding draws per (step, param); replica checksum stays at ulp level over 200 steps |
| C8 | Counters rank-uniform check | `counters.check()` per rank can raise on one rank only → hang at next collective (`TWO-GPU-DDP.md:27`) | Counter snapshot check is a boundary op (§5): allreduce the violation flag with C3's decision tensor before any rank raises; journal convention states per-rank vs world totals explicitly (`tok_s` × world or labelled per-rank, `TWO-GPU-DDP.md:147-148`) | Test: mechanism counter zero on one rank's shard → run-wide decision, no hang, `MissingReport` names the same mechanism on all ranks |

Also carried, not P0: `find_unused_parameters` cost at experts=1 (freeze
the inert router instead, `TWO-GPU-DDP.md:29`); `broadcast_buffers=False`
for stateful buffers (`TWO-GPU-DDP.md:26`); LR schedule is step-counted —
at fixed per-rank batch, halve the step count for a token budget
(`TWO-GPU-DDP.md:36`); SFT token-weighted loss across ranks is out of v1
(pretrain only, `TWO-GPU-DDP.md:32`).

## 4. Precision paths

### 4.1 sm90 (H100) FP8 fine-grained vs consumer (sm120) FP4

DeepSeek FP8 training (VERIFIED, `DEEPSEEK-STACK.md:131-158`): all three
Linear GEMMs (Fprop/Dgrad/Wgrad) in FP8 E4M3; embedding, head, gating,
norms, attention stay BF16/FP32; FP32 master weights/grads, BF16 moments;
fine-grained online scaling — activations 1×128 tiles, weights 128×128
blocks; FP32 promotion on CUDA cores every N_C=128 MMA elements; FP8
cached activations; FP8 dispatch in MoE, combine stays BF16. Rel. loss
error vs BF16 <0.25% at ~16B/1.33T and ~230B/0.9T (VERIFIED claim).
DeepGEMM kernel side: SM90 needs FP32 scale factors, SM100 packed UE8M0
(`DEEPSEEK-STACK.md:140-143`); DeepGEMM/FlashMLA binaries are SM90/SM100
only — steal designs, not wheels (`DEEPSEEK-STACK.md:350-353`).

Gate for adopting FP8 on H100 (stricter than the paper's claim, per
owner brief): **fixed-checkpoint CE parity vs bf16 ≤0.1% relative** (the
`NVFP4-WAS-WRONG` protocol: eval never in lowbit; our nvfp4 failure was a
wrong-function failure, CE 6.7651 vs 10.1807 dense on the same checkpoint,
`DEEPSEEK-STACK.md:145-152`), plus same-window whole-step tok/s vs the
incumbent arm. Backward GEMM is 31.5% of step and non-GEMM 55%
(`DEEPSEEK-STACK.md:307-310`), so FP8 GEMM alone caps near ~1.5× — the
gate is parity first, speed second (§0 hierarchy).

### 4.2 Unified kernel interface contract

One signature set for every op (blueprint §1.2 form:
`scaled_mm(a, b, *, direction)`, `quantise`, `rmsnorm`, `kda_chunk`,
`adam8bit_bucket_step`, `clip_epilogue`). Backend binding happens once at
startup in `core/caps.py` (§0.1 allowlist): `sm90 → FP8 fine-grained
(1×128 act / 128×128 weights, online scales, fp32 promotion)`,
`sm120 → FP4 nvfp4 path as today`. Callers never branch on device class;
the op contract (shapes, dtypes in/out, counter fires per call, stated
tolerance) is identical. Ternary weights are unchanged on both classes
(ternary is the weight format; fp8/fp4 is the GEMM operand path).

FP4-first hierarchy on consumer cards is unchanged: vendor `scaled_mm`
forward adopted (483 TFLOP/s measured, 87% of fp4 peak,
`ENGINE-V3-BLUEPRINT.md:356`); fp4 `dx` rejected under graph (cuGraphLaunch
segfault, refused at load, `ENGINE-V3-BLUEPRINT.md:357`); fp4 `dw` default
flip gated on the one-sided Δeval ≤ +0.02 + no-cliff ≥2000-step gate
(`ENGINE-V3-BLUEPRINT.md:358`). On H100 the FP8 path replaces the fp4
operand path by the same replacement mechanism — old binding deleted in
the caps change, no runtime switch.

### 4.3 dtype census ledger per device class

Consumer ledger (VRAM-LEAN Tier-2 design): bf16 ledger ≈321k elements
(0.168% of params at 191M) — per-row ternary scales 201,324 + residue
block scales ≈91,305 + GaLore moment block scales ≈28,500; fp32 stored
elements 0 (`VRAM-LEAN.md:186-195`). On sm90 the FP8 backend needs FP32
scale factors (DeepGEMM README, `DEEPSEEK-STACK.md:140-142`), so the
ledger target is **recomputed per device class**, not copied: scales for
FP8 GEMM operands are fp32 (bytes = elements × 4), ternary row scales
stay bf16 (weight format unchanged), and the census table gains an sm90
column. The fp4-dw census (`dw` scale-grad stash identity,
`ENGINE-V3-BLUEPRINT.md:358`) is a consumer-path artifact; on H100 the
equivalent census is the FP8 Wgrad scale ledger. Each class's ledger is
journaled at run start (mechanism→counter registry); an enabled-but-
unrun ledger raises `MissingReport` as usual.

## 5. Fault tolerance for multi-day runs

### 5.1 Sharded checkpoint format

Per-rank shard files (`ckpt/step<N>/rank<r>.pt`) + `manifest.json`:
step, world size, per-shard SHA-256, per-shard byte counts, code identity
(`tree_sha256`, `train/checkpoint.py:33,367-368`), config hash, RNG
offsets per rank (C7 counters). Commit protocol reuses the existing
atomic pattern: write shards beside the target, fsync, rename; publish
`manifest.json` last by atomic rename; fsync directory
(`train/checkpoint.py:63-85,212-251`). A checkpoint is visible iff its
manifest rename completed — a crash mid-write leaves the previous
checkpoint intact (existing guarantee, `train/checkpoint.py:212-216`).
Rank0 writes the manifest; each rank writes only its own shard (removes
the 2× IO + prefix hazard, `TWO-GPU-DDP.md:25`). Resume refuses on:
missing shard, hash mismatch, manifest step ≠ shard step, world-size or
code-identity mismatch (extend `_RESUME_KEYS` per
`ENGINE-V3-BLUEPRINT.md:506`).

### 5.2 Resume equivalence gate

As stated in §0.2: bitwise shard equality at restore (hashes equal), ≤1e-6
relative loss divergence over the first 10 steps post-resume vs the
uninterrupted same-seed run, ≤0.02 absolute paired delta over 200 steps.
Kill drill: `SIGKILL` one rank mid-run → heartbeat timeout → survivors
abort `LoudError` → resume from last committed manifest → gate above
passes. This is the §0.2 kill-one-rank drill; it runs in the cluster
phase exit criteria (§8), not as an optional extra.

### 5.3 Heartbeat / straggler policy

Per-rank heartbeat file (or process-group watchdog) updated at every
boundary op (eval/checkpoint/flush cadences, R5 `ENGINE-V3-BLUEPRINT.md:273-276`).
Consumers treat a heartbeat older than the timeout (design: 3× the
checkpoint interval, stated in config) as rank loss → §5.4. Straggler
policy: no step-time rebalancing inside a run (data composition is fixed
per §6); a chronically slow rank is a Gate 0/topology fact (T3 duty), not
a runtime adaptation — unequal per-rank batch exists in the bench
(`TWO-GPU-DDP.md:61-66`) but is a startup config choice, never a mid-run
mechanism.

### 5.4 Elastic membership

**Rank loss = abort-all + restart-from-shard.** No elastic continue on
N−1 ranks: replica divergence after a missed collective is silent wrong
training (C3 class), and §0 reliability outranks availability. Restart
relaunches the full world from the last committed manifest; the journal
records the restart with the manifest step. (True elastic membership
would need grad-sync removal mid-run — a new mechanism with its own
OpenSpec + parity burden; not in this design.)

### 5.5 Journal aggregation

Per-rank `run.jsonl` (rank0 canonical + rank<r> files) with a merge
contract: merged index lists (step, rank, record kind) for every record;
merge refuses (`LoudError`) on any gap or duplicate. Boundary-only host
reads preserved per rank (R1/R3/R5 unchanged, `ENGINE-V3-BLUEPRINT.md:257-276`);
the merged journal's `tok_s` states world-aggregate or per-rank label
explicitly (`TWO-GPU-DDP.md:147-148`). ≤50 records lost on kill per rank
(R5 trade, bounded by `ckpt_every`) is stated, not hidden.

## 6. Data at cluster scale

Shard streaming: token bins are memmap `uint16` streams, never read whole
(`data/bin.py:1-3` current). Windows are a pure function of `(seed, step)`:
starts drawn from `default_rng([seed, step])` (`data/bin.py:43-46,103`).
Per-rank determinism proof: define the global draw at step s as the first
`world × batch` starts from `default_rng([seed, s])`; rank r takes slice
`[r·batch, (r+1)·batch)` — the union over ranks equals the single-GPU
global batch at batch×world (test: concatenated per-rank windows ≡
single-process draw, bitwise). This replaces the bench's
`step*world + rank` window-index scheme (`TWO-GPU-DDP.md:32`), which is
statistically comparable but NOT the same windows; the draw-slice scheme
makes multi-rank data bitwise-identical to single-rank at scaled batch,
which the resume gate (§0.2) needs. Caveat carried: SFT masked
token-weighting across ranks is out of v1 (`TWO-GPU-DDP.md:32`).

Dedup placement: pre-train, offline, before any bin is written (dedup is a
corpus-build step, not an engine step; engine consumes finished bins).
Per-rank read pattern: each rank memmaps the same bin file (read-only,
page-cache shared) or its own shard replica if the volume is
node-local (T10 decides); `prefetch` is read-only advice, safe from all
ranks (`data/bin.py:49-82`; `TWO-GPU-DDP.md:38-42`).

`/mnt`-style staging on MTS volumes: UNKNOWN. Known facts: the rental VM
has no `/mnt` data (`tools/rent_bench/RUNBOOK.md:49`); shipped configs
point at a local `/mnt/...` heldout path that must be rewritten for rental
(`RUNBOOK.md:134-143`). Probe (Gate 0, T10): `ls /mnt; df -h; findmnt`
plus a streaming-read timing on the actual data volume; the staging
contract (volume path env, replica vs shared memmap) is written from that
measurement, not assumed here. Mandatory rental assets today ≈777MB
(`RUNBOOK.md:49-53`); cluster-scale corpus volumes are a Gate 0 output.

## 7. Cost model (parametric)

Inputs, labelled: MTS price 30 BYN/day per 4GB slice, linear —
**REPORTED-BY-OWNER, unverified** (`CHEAP3B.md:117-119`); FX 1 USD = 3.0
BYN **ASSUMED** (`CHEAP3B.md:70-72`); H100 effective 300 TFLOP/s/GPU
**ASSUMED** (~30% MFU on ~989 BF16 peak, never measured on our stack,
`CHEAP3B.md:58-61`); local electricity 0.35 kW wall **ASSUMED** ×
$0.05/$0.15/$0.30 per kWh (`CHEAP3B.md:62-69`). Market cross-check
(VERIFIED-fetched, `CHEAP3B.md:108-116`): Lambda H100 PCIe $3.79/GPU-h,
SXM $4.69, 8× $4.59 central; RunPod PCIe Secure $2.89/h.

Parametric form (no measured TFLOP/s substituted until Gate 0):

```
slice_days   = C / (eff_TFLOPs_per_slice × 86400)          # per slice
BYN_cost     = slice_days × price_per_slice_day(tier)      # price REPORTED, tiers T9
GPU_hours    = C / (eff_TFLOPs_per_GPU × 3600)             # market path
USD_cost     = GPU_hours × market_rate                     # $2.89–4.89
local_USD    = (C / 29.10e12 / 3600) × 0.35 × tariff       # 29.10 TF MEASURED local
```

Target: 60B-token sparse run (MoE3B active 116.06M ⇒ C = 6·116.06e6·60e9
= 4.18e19 FLOP, `CHEAP3B.md:79-87`; note this is 25.9× less compute than
dense G1's 1.08e21 — pre-G1 by the CHEAP3B definition, `CHEAP3B.md:123-130`).

| scenario | eff TFLOP/s/slice | slice-days | BYN (30/slice-day REPORTED) | wall pooled ×6 | market cross-check |
|---|---|---:|---:|---:|---|
| (i) full-chip time-slice, ≥50% duty | 150 ASSUMED | 3.22 | **97 BYN ≈ $32** | 0.54 d | — |
| (ii) MIG-like 1/7 compute | 42.9 ASSUMED | 11.28 | **339 BYN ≈ $113** | 1.88 d | — |
| (iii) full die (80GB tier, price UNKNOWN-T9) | 300 ASSUMED | 1.61 GPU-days | price × 1.61 (placeholder) | 1.61 d on 1 GPU | 38.7 GPU-h ⇒ **$112 (RunPod) – $189 (Lambda)** |

(Scenarios (i)/(ii) and the pooled walls are CHEAP3B's arithmetic,
`CHEAP3B.md:197-212`; scenario (iii) market figures from `CHEAP3B.md:170-177`.)
Local comparator for the same FLOP: 4.18e19 / 29.10 TFLOP/s = 399 h ×
0.35 kW = 140 kWh ⇒ **$7/$21/$42** at the three tariffs
(`CHEAP3B.md:155-157`) — cheapest $, slowest wall. G1-isoFLOP reference
(1.08e21): (i) 2,500 BYN ≈ $833 / 13.9 d pooled×6; (ii) 8,750 BYN ≈
$2,917 / 48.6 d; market $2,890–4,890 / 41.7 d on 1×H100
(`CHEAP3B.md:203-206,170-174`). All MTS figures reprice from Gate 0
measured eff-TFLOP/s (T3) and written tier prices (T9); until then every
BYN number carries the REPORTED-BY-OWNER label.

## 8. Phased adoption plan

Cluster phase inserted into the blueprint's phases 0–4 order
(`ENGINE-V3-BLUEPRINT.md:532-538`) as **Phase 5 (cluster-hardening)**,
after Phase 4 module split; Gate 0 measurement (§1) may start in parallel
any time after Phase 1 (it needs only the rent_bench kit + a rental day),
but no cluster code merges before its OpenSpec change. P0 distributed
fixes (§3) land inside Phase 5's first changes; the blueprint's own
verify/Lean/CI gates (§5.2–5.3 there) apply unchanged at each phase.

**Blocking rule (from §0, applies at every phase):** a red architecture
gate (§0.1) or reliability gate (§0.2) blocks phase exit AND blocks every
speed claim for that phase. A phase may not report tok/s, scaling
efficiency, or cost-per-token until its §0.1/§0.2 gates are green in the
same tree/run. Speed never buys a skipped parity/determinism/resume check.

| phase | OpenSpec change | content | exit gates (exact) |
|---|---|---|---|
| 0 CI fixes + ratchet (blueprint) | `ci-frozen-gates` | as blueprint §7 | `tools/file-size.sh` exit 0; `make -n regression` exit 0; `openspec validate --all --strict` (`ENGINE-V3-BLUEPRINT.md:534`) |
| 1 sync elimination (blueprint) | `zero-sync-step` | R1–R7; device-tensor finite flag (C3's local half) | `verify/sync_gate.py` hot=0; paired 200-step Δloss ≤0.02 (`ENGINE-V3-BLUEPRINT.md:535`) |
| 2 data pinned pipeline (blueprint) | `pinned-data-pipeline` | R4 double-buffer; draw-slice window scheme (§6) lands here as the function the cluster phase consumes | batch-identity bitwise per `(seed, step)` incl. multi-rank slice test (§6) |
| 3 kernel consolidation (blueprint) | `kernel-consolidation` + per-op changes | one impl per op; FP8 fine-grained design enters as the sm90 binding candidate behind the §4.1 parity gate | `verify/parity/` green per op; Lean L1/L2 for attention ops (`ENGINE-V3-BLUEPRINT.md:537`) |
| 4 module split + deletion (blueprint) | `engine-module-split` | to ≤6,800 lines; `core/caps.py` created (startup dispatch only, §0.1) | counter ≤6800 (§0.1); `make check` green; import-boundary green (`ENGINE-V3-BLUEPRINT.md:538`) |
| 5a Gate 0 measurement (no src change) | — (evidence doc) | rent tiers, run T1–T10 probes (§1), write topology verdict | probe JSONs + written tier prices on disk; §2 strategy row selected by the T-thresholds; spend ≤ probe budget (`CHEAP3B.md:320-321`) |
| 5b distributed correctness | `distributed-step` | C1–C8 (§3): LossWrapper, scale allreduce, synced finite flag, eager-sync phase outside capture, per-device gpulock, rank0 journal/checkpoint, per-(step,param) SR seeding | §3 gate tests all green; capture trace has zero collectives (C4); §0.1 grep gate green incl. caps allowlist |
| 5c precision paths | `fp8-sm90-backend` | sm90 FP8 fine-grained binding in `core/caps.py`; sm120 FP4 path unchanged; per-class ledger (§4.3) | CE parity vs bf16 ≤0.1% rel (fixed checkpoint, eval guard on) + same-window tok/s reported; per-op OpenSpec+Lean; ternary path byte-identical |
| 5d fault tolerance | `sharded-checkpoint-resume` | §5 format, manifest atomic commit, heartbeat, abort-all restart, journal merge | kill-one-rank drill PASS (§0.2); resume equivalence (§0.2 tolerances); journal completeness or `LoudError` |
| 5e scaling validation | — (evidence doc) | N=1,2,4 same-engine runs on target tier | scaling ≥70% at N=4 same-mode AND >1.44× the 1× graph baseline (§2.3), else report "lanes win" and ship world=1; all §0.1/0.2 gates green in the same runs |

First executable step after the PR stack lands (PR0 #6 / PR1 #5 already on
GitHub per manager): **Gate 0 probe on the cheapest MTS tier** — rent 1
day at the 4GB tier (30 BYN REPORTED), run `probe_gpu.py` +
`bench_throughput.py` + the 200-step trainer leg (`RUNBOOK.md:111-163`),
file the JSONs, apply the T1/T3 thresholds. Cost ≈$10 ASSUMED FX for the
single-slice probe (`CHEAP3B.md:292-293`); everything else in §8 waits on
that verdict plus blueprint Phases 0–1.

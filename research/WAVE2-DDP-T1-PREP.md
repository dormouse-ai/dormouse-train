# WAVE2-DDP-T1-PREP: implementation map for T1 (`train/dist.py`)

Date: 2026-12-13. Read-only prep; no code edited. Report only (sketch in
Appendix, ≤60 lines).

Sources read via `git show` from `train/` repo:

- Design: `research/WAVE2-DDP-DESIGN.md` (T1 row `:570`, probe §2 `:372-419`,
  order §1.B2 `:133-159`, equivalence §3 `:486-491`).
- Snapshots: `v3@2d9a17f` (integration, `wt-v3` HEAD at read time),
  `v3-m1-step@81b3dbf`, `v3-m7-trainer@def16da`.
- Verified by hash: `step.py`, `graph.py`, `optim/eightbit.py` are
  byte-identical `v3`==`v3-m1-step`. `trainer.py`, `gpulock.py`, `freeze.py`,
  `resume.py` byte-identical across design-era trees except trainer
  (`v3` trainer is +92 lines vs m1 from M5/M8/M9 integrates; design anchors
  from `7683cb8` drift by up to ~10 lines in trainer only). All anchors below
  are `v3@2d9a17f` unless tagged `[m7]`. Paths are package-relative to
  `src/dormouse_train/` (design's `train/...` = `train/` package dir).

Baseline (design `:29-35`, confirmed in code): `[wt-v3]` step semantics win:
device finite-mask, cap-first, zero host reads (`train/step.py:3-32`).

## A. What T1 is (and is not)

T1 = new `train/dist.py`: P0 env resolve, P1-P4/P6 probe, flat grad buffer +
allreduce-mean, MIN flag sync, replica checksum (design `:570`). Consumers
(T2 step, T3 refusals, T4 gpulock, T5 journal/ckpt) are separate tasks; T1
must freeze the `Topology` shape and `GradSync` API they consume. T1 alone
cannot launch 2 ranks: gpulock (T4) still refuses rank>0, step does not sync
(T2). T1 alone is safe to land: world=1 path is a no-op (below).

## B. `train/dist.py` breakdown: design's ~220 LOC claim, reconstructed

Signatures follow repo style: `mypy strict` (`pyproject.toml`), 100-col ruff,
`LoudError(what, escape)` (core `errors.py`), `__all__` per module.

| # | Function / unit | Signature | LOC |
|---|---|---|---:|
| 0 | docstring, imports, `__all__` | | 10 |
| 1 | `Topology` (frozen dataclass) + `as_dict()` | see below | 14 |
| 2 | `resolve_topology` (P0) | `resolve_topology(env: Mapping[str, str] \| None = None) -> Topology` | 20 |
| 3 | `device_inventory` (P1) | `device_inventory(count: int) -> list[DeviceFact]` | 18 |
| 4 | `peer_access` (P2) | `peer_access(world: int) -> None` (raises) | 10 |
| 5 | `init_group` (P3) | `init_group(topo: Topology) -> None` | 12 |
| 6 | `probe_allreduce_bw` (P4a) | `probe_allreduce_bw(topo) -> dict[str, float]` | 28 |
| 7 | `probe_pingpong` (P4b) | `probe_pingpong(topo) -> dict[str, float]` | 20 |
| 8 | verdicts (pure helpers) | `check_homogeneous(facts)`, `bw_verdict(...)`, `latency_verdict(...)` | 12 |
| 9 | `probe_topology` (P0-P6 orchestration) | `probe_topology(topo: Topology) -> Topology` | 14 |
| 10 | `GradSync.__init__` | `__init__(params, *, enabled, device, dtype=float32)` | 16 |
| 11 | `GradSync.sync_` | `sync_(self) -> None` (in-place; assumes T2 pre-scrub done) | 20 |
| 12 | `GradSync.sync_min_flag` | `sync_min_flag(local_ok: Tensor) -> Tensor` | 8 |
| 13 | `GradSync.replica_checksum` | `replica_checksum() -> Tensor` (bench form, `tools/ddp_bench.py:203-212` lineage) | 8 |
| 14 | world=1/singleton helpers, `_loud()` | | 10 |
| | **Total (claim reconstruction)** | | **220** |

`Topology` fields (freeze this shape in T1; T2-T5 consume):
`world_size, rank, local_rank: int; device: torch.device; backend: str`
(`"nccl"` / `"none"`); `device_key: str` (gpulock key, T4); `probe: dict[str, Any]`
(JSON-able P1/P4 facts for the T5 journal `start` record).

Honest estimate: **235-260 LOC**, not 220. Overrun drivers the claim omits:
presence assertion in `sync_` (+8, §G.R3), `ALLOW_SHARED` refusal at world>1
(+3, design B5 — belongs in T1 probe order P0.5), init timeout/env-chain
message (+6, §G.R12), and mypy-strict annotation overhead on probe dicts.
The 220 figure is achievable only if ping-pong is ring-only (rank→rank+1),
not all ordered pairs (§G.R9). No `core/caps.py` in T1 (§G.R6): 0 LOC.

World=1 contract (T1 must preserve): no torchrun env → `Topology(1,0,0,
device=<trainer-resolved>, backend="none")`; `probe_topology` records P1
single-device facts only, skips P2-P4, never calls `init_process_group`;
`GradSync(enabled=False)` allocates no flat buffer and `sync_` returns
immediately. Trainer behaviour at world=1 must stay byte-identical except
the gpulock filename when T4 lands (§E).

Precedent to reuse, not copy: `tools/ddp_bench.py` (on disk in `train/`,
untracked in `v3`): env parse `:82-84` (unguarded `int()` — crashes
`ValueError`, P0 must do better), `set_device` after init `:90-91` (probe
must set device **before** NCCL init), cat-per-step flat `:162` and
`p.grad =` rebind `:167` (both rejected here, §G.R3), MIN flag + `.item()`
`:175-178` (host read refused in engine hot files). Inventory precedent:
`tools/rent_bench/probe_gpu.py:69-77` (`get_device_properties`, `props.uuid`
getattr-guarded).

## C. Insertion points: scale-then-sync in the step path (T2 consumer contract)

`train_step` (`v3` `train/step.py:77-88`). Current order: zero `:130` →
prepare `:131` → fwd/bwd per micro `:137-156` → `quant.scale_grads` `:157`
(inside `with quant.deferred_scale():` `:136`) → counters `:159-162` →
`grads` list `:164` → `param_clip()` `:169-172` → finite mask `:173-194` →
`_scrub` `:196` → `clip_grad_norm_` `:197` → `optimizer.step()` `:198`.

T2 inserts, in this exact order (design `:135-146`, verified compatible
except §G.R1):

1. After `:164` (`grads` built), before `:169` (`param_clip`):
   `local_ok = isfinite(loss_sum) & all-finite(grads)` — device bool scalar,
   same stack pattern as `:188-192`. This is the pre-scrub flag (see R1).
2. Pre-sync scrub loop (new, ~3 lines): `nan_to_num_` every grad. **Not**
   `_scrub` (`:52-60` also muls mask — wrong here).
3. `dist.sync_()` — collective 1 (flat allreduce-mean). New keyword arg on
   `train_step(..., dist: GradSync | None = None)` after `param_clip` `:87`;
   trainer passes it at `trainer.py:628-637`. `None` = current behaviour.
4. `:169-172` `param_clip()` unchanged, now post-sync.
5. Mask `:173-194`: world>1 branch replaces the `else` arm with
   `(local_ok & dist.sync_min_flag(local_ok)).to(dtype)` — collective 2.
   World=1 arm (`:188-193`, post-cap) unchanged. `bad_steps` `:194` then
   carries the synced count automatically.
6. `:196` `_scrub(grads, finite_mask)` **unchanged**: its `nan_to_num_` is
   identity on synced finite grads (plus overflow guard), mul applies mask.
7. `:197-198` unchanged.

Also in T2, one line: `sync_checks=True` (`:86`, bench arm `:173-184`) at
world>1 → `LoudError` (host-branch arm must never run distributed; §G.R13).

`[m7]` equivalents (for reference only — **do not implement on m7**):
`scale_grads` `step.py:135`, host `bool()` `:157-170`, early return
`:171-175`, clip `:176`, step `:177`. m7's host-branch semantics are
superseded by the v3 baseline; m7 worktree needs integration rebase, not
DDP edits. Graph arm: no insertion (refused at world>1, §D); v3
`graph.py:_body` order is cap `:253-254` → mask `:259-269` → scrub → clip
`:270`, matching eager cap-first.

`scale_grads` facts the order depends on (v3 `model/quant.py:341-379`):
stash branch pops into `scale.grad` under `no_grad` `:365-367`; non-stash
assigns `scale.grad = (shadow.grad*code) summed` `:377`. Both **rebind**
`scale.grad` to a fresh tensor each step — sync at step 3 above reads the
current `.grad`, correct. Local-first is required for the stash (design §3
proof `:443-463`); sync-then-scale would compute the quantised-dt form.

## D. Graph refusal sites (B4 — three named, third is an explicit non-site)

1. `train/graph.py:88` `_refuse(model)` → `_refuse(model, *, distributed:
   bool = False)`; first check raises `LoudError("collectives cannot live
   inside a captured replay; run eager at world>1", ...)` (design text).
   `GraphStep.__init__` (`:133-146`) gains `distributed: bool = False`
   (after `body_only` `:145`); call site `:175` passes it. `_refuse` stays
   pure-config (CPU-testable), capture (`_build` `:213`) never reached.
2. `train/trainer.py:295-311` refusal block in `_run_loop` (beside SFT
   `:295`, optimizer `:301`, accum `:307`; before `build()` `:312`): add
   `cuda_graph and self.topology.world_size > 1` → `LoudError`. Note:
   `Journal.open` at `:290` precedes this block — refusal raises before any
   journal **write**, but the file is opened on all ranks; clean only once
   T5's rank0 shim exists. Interim (T3 before T5): correct refusal, empty
   `run.jsonl` artifact on rank>0. Acceptable, note in commit.
3. **Non-site:** `config_validate.py` gets **no** world check (config layer
   has no topology and must not read env). Existing v3 graph refusals
   (`:93-101, :281-283, :467-472, :655-657, :765-769, :819-834,
   :900-910`) stay world-blind. Defence in depth is sites 1+2 only.

Trainer `GraphStep(...)` construction (`trainer.py:468-478`) must also pass
`distributed=...` so site 1 fires even if a future caller bypasses site 2.
Split-body graph remains DEFERRED (design T9); do not touch `_body`.

## E. Gpulock per-device change points (T4; T1 probe supplies the key)

Current: `CLAIM` from env `DORMOUSE_GPU_CLAIM` else
`~/.dormouse-gpu-holder` (`train/gpulock.py:30`); single `_HELD` fd `:33`;
`claim(out_dir)` `:114`, bypass `DORMOUSE_ALLOW_SHARED=1` `:122`, early
return if held `:124-127`; `flock` `:128-152`; `_refusal(record)` names
`CLAIM` `:104-111`. Call site `trainer.py:118-124` (claim before
`self.device` resolved `:130-133`).

Changes:

- `gpulock.py:30` keep `CLAIM` as base. Add `_claim_path(device_key)`:
  `device_key None` → `CLAIM` verbatim (keeps `tests/test_gpulock.py`
  monkeypatching `gpulock.CLAIM` at `:51/:63` and subprocess holders
  `:23-24` green unchanged); key set → `CLAIM.with_name(CLAIM.name + "." +
  key)`. `DORMOUSE_GPU_CLAIM` env override therefore also gets suffixed in
  production — document; tests/dev without key unaffected.
- `gpulock.py:114` `claim(out_dir, device_key: str | None = None)`; `:128`
  opens `_claim_path(device_key)`; `:124-127` early return gains key check:
  second claim with a **different** key in one process → `LoudError` (v1
  owns exactly one card; silent ignore would mask layering bugs).
- `gpulock.py:104` `_refusal(record, path)` — parameterise (message names
  the actual per-device file to delete).
- `trainer.py:118-133` thread: probe first (sets `self.device =
  cuda:{LOCAL_RANK}` + `set_device`), then claim:
  `_claim(config.train.out, device_key=self.topology.device_key)` under the
  existing CUDA guard (`:123` `resolved.startswith("cuda")` replaced by
  probed device type). `heldout_bytes` `:127-129` (pure CPU) order-free.
- **Missed by design T4:** `preflight.py:38,151` imports `CLAIM` and opens
  it directly for holder health. Per-device suffix breaks it (opens base
  file, reports no holder mid-run). T4 must glob `holder.*` or derive the
  key — include `src/dormouse_train/preflight.py` in T4 files (+10 LOC).
- Device key source: `torch.cuda.get_device_properties(i).uuid`
  (`probe_gpu.py:77` precedent) preferred over design's ctypes
  `cuDeviceGetUuid` (§G.R8); fallback `f"{socket.gethostname()}.{local_rank}"`
  marked `ponytail: <ceiling>, <upgrade path>` per repo style.
- `ALLOW_SHARED=1` refusal at world>1 (design B5): check in `dist.probe`
  (P0.5, pure env, before any CUDA call) so CPU unit tests cover it.

World=1 note: with T4, world=1 claim filename becomes
`~/.dormouse-gpu-holder.<uuid>` — design's "world=1 byte-identical" (§B5)
is false for the filename (observable by `preflight.py` and operators).
Accept and document, or special-case world=1 to the base name (ponytail:
prefer special-case only if a consumer breaks; preflight fix makes it moot).

## F. Test plan (probe unit tests; T1-owned = `tests/test_dist.py` new)

CPU-only CI: probe verdict logic must be pure helpers (inject env mappings,
device facts, fake collectives). Real CUDA/NCCL exercised only in T7 gates.

T1 (`tests/test_dist.py`, ~180 LOC):
1. `test_resolve_no_env_is_singleton` — world=1/rank0/backend none.
2. `test_resolve_torchrun_env_parsed` — full env → fields + `cuda:{local}`.
3. `test_resolve_partial_env_refuses` — parametrized: each of
   `WORLD_SIZE/RANK/LOCAL_RANK` missing → `LoudError` naming it.
4. `test_resolve_non_integer_refuses`; `test_resolve_rank_out_of_range_refuses`.
5. `test_probe_refuses_shared_bypass_at_world2` — env world=2 +
   `DORMOUSE_ALLOW_SHARED=1` → `LoudError` (no CUDA touched; order P0.5).
6. `test_check_homogeneous_refuses_mixed_classes` / `_accepts_uniform` —
   fake `DeviceFact` lists (5070Ti+5060Ti mix refuses, per design P1).
7. `test_bw_verdict_thresholds` — formula `2(N-1)/N·size/time` at N=2,4;
   boundaries 25 GB/s (refuse) / 100 GB/s (warn), latency 20/100 µs.
8. `test_grad_sync_mean_with_fake_collective` — CPU params + injected
   all_reduce computing hand mean; includes a scale-shaped param; bf16
   grads round-trip values (f32 flat cast documented).
9. `test_grad_sync_none_grad_refuses` — presence rule (§G.R3) if adopted.
10. `test_sync_min_flag` — one rank 0 → all masks 0; all 1 → 1 (fake MIN).
11. `test_replica_checksum_detects_drift` — identical→spread 0; perturbed→>0.
12. `test_topology_as_dict_is_json_serializable`.
13. `test_sync_path_has_no_host_reads` — reuse `Scalars` dispatch counter
    from `tests/test_step_syncs.py` around `GradSync.sync_` (fake collective
    = tensor ops only) → zero `_local_scalar_dense` reads.

Adjacent tasks (listed here so T1 API choices don't foreclose them):
T4 `tests/test_gpulock.py`: two device keys both win; same key second
refuses; existing tests unchanged green. T3 `tests/test_graph.py`:
`_refuse(model, distributed=True)` raises (real small model, CPU);
trainer-level graph+world refusal via monkeypatched `probe_topology`.
T2 `tests/test_step.py`: `train_step(..., dist=fake)` hand-mean step;
NaN-grad divergence case (§G.R1). T7 gates per design §5 (G-DATA,
G-SCALE-UNIT, G-FINITE, G-PARITY-10/200, G-REPLICA, G-RESUME, G-KILL).

## G. Risks: where design assumptions mismatch current code

**R1 (load-bearing) Cap order vs finite-flag timing.** Design B2 (`:138-145`)
captures local finite flags *pre-scrub*, scrubs, syncs, **then** `param_clip`,
then MIN mask. Current v3 contract is cap-*first* (`step.py:3-8, :164-172`;
`graph.py:251-254`): a seeded `PerParamClip` rescues an inf/NaN grad
per-parameter (`mul_(factor).nan_to_num_(0)`, `gradclip.py:98-117`) and the
post-cap mask then steps. Design order forfeits rescue at world>1: locally
bad rank contributes zeros, MIN mask zeroes the whole step. That is coherent
(cap-after-sync = single-rank-global cap(mean) on **finite** steps, so §3's
equivalence `up to reduction order` holds for finite steps only), but the
design's "same whole-step semantics as single-rank" (`:158`) and §3 claim
(`:486-491`) are overbroad: seeded-cap inf-grad steps diverge (single rank
steps rescued; world-N zeroes). Unseeded first-step cap agrees (measure-only,
`step.py:167-168`). **Decision needed:** adopt design order + amend §3 claim
to finite steps + add G-FINITE-GRAD test (T2), or capture flag post-cap-local
(double cap semantics, breaks equivalence differently). Prep recommendation:
adopt design order; flag capture is pre-cap by necessity (scrub destroys the
inf evidence cap would need). Do not let implementer silently pick.

**R2 `_scrub` reuse statement incomplete.** Design B3 "`_scrub` consumes MIN
mask unchanged" (`:173-174`) is true only for the post-sync call (§C.6). The
pre-sync scrub is a second, new pass not present in current code. T2 +~6 LOC
over design's mental model; no API break since `_scrub` stays whole.

**R3 Flat buffer: dtype, presence, pointer identity (design silent).**
(a) bf16 shadow runs (`trainer.py:190-199`, `model.to(torch.bfloat16)`)
produce bf16 grads; design never names flat dtype. Decision: f32 flat,
cast in/out (better mean precision; differs in last ulp from bf16 allreduce —
acceptable, §3 already disclaims bitwise). (b) `grad is None` asymmetry:
design proves stash consumption symmetry under refused arms (§3 `:457-463`)
but a trainable param with grad on rank A only must either receive the
gathered mean copy (correct) or all-None params must never be assigned a
zero grad (Adam would decay-step them; design B11 names only the E=1
router). Rule for T1/T2: presence is symmetric by construction under B9
refusals; assert it — one extra MIN-allreduce on a presence flag inside
`sync_` (pack beside finite flag), `LoudError` on violation. Fail-fast beats
silent param drift. (c) Gather must `copy_` into existing `.grad` storages,
never rebind `p.grad = view` (bench `:167` pattern): `PerParamClip._publish`
walks grad data_ptrs (`gradclip.py:125-138`) and the fused path republishes
only on pointer change per call — rebinding works there but breaks captured
addresses and any future pointer-keyed state; `copy_` is strictly safer.
Scale grads are rebound by `scale_grads` itself (`quant.py:367,377`) —
sync reads `.grad` fresh each step, fine.

**R4 Device resolution: nothing sets the current device today.** No
`torch.cuda.set_device` in engine (bench only, `:91`, and after init).
torchrun sets env but every rank defaults to `cuda:0`; CLI `--device` is one
string for all ranks (`cli.py:231`), `Trainer` default resolves bare `"cuda"`
(`trainer.py:122,131`). Design P0 `device = cuda:{LOCAL_RANK}` (`:386`)
therefore needs teeth T1 must add: `probe_topology` calls
`torch.cuda.set_device(local_rank)` before NCCL init and before any
allocation, and `Trainer.__init__` refuses an explicit `--device` that
conflicts with the probed device (`args.device` not in
`(None, f"cuda:{local_rank}")` → `LoudError`). Bench passes
`device=cuda:{local}` (`ddp_bench.py:87,109`) — compatible.

**R5 "Fused arm" ≠ what `build_8bit` builds by default.** Design §3
(`:477-484`) means built-in `AdamW8Bit` mode `"triton"` → `_step_fused`
(`eightbit.py:337-338, :605-632`), seeded `(k, salt)` (`:569, :586`).
But `build_8bit` (`:686-697`) prefers **bitsandbytes** `AdamW8bit` whenever
CUDA + importable (its SR RNG is internal, not `(k,salt)`-seeded —
rank-uniformity UNKNOWN), else triton if importable, else batched
(`:698-705`, global-RNG `randint` `:486`). And `_step_fused` itself falls
back to `_step_batched` when per-param step counts are non-uniform
(`:621-623`) — intermittent `grad=None` params trigger it (see R3b).
Consequences: (i) the fused-only refusal cannot be a config-time P5 check;
it must inspect the **built** optimizer (class + `.mode`) after
`trainer.py:312 build()`, i.e. T3 refusal site moves post-build for this
one arm; (ii) bnb arm at world>1 must be refused until its RNG is proven
rank-uniform; (iii) `resume._draws_randomly` (`resume.py:162-166`) takes
config only — design's "drop the clause for the fused arm" needs the built
arm threaded in (signature change, ripples to `:228`). T1 probe P5 therefore
checks only config-visible arms pre-build; SR-arm verdict is T3 post-build.

**R6 `core/caps.py` does not exist.** Design T1 row (`:570`) lists it;
MTS `:45` path is `src/dormouse_train/core/caps.py`, marked *created* in a
future step (§8 row 4, `MTS-H100-ENGINE.md:413`). Neither tree has it
(core HEAD `8237d4d` has no `caps.py`; train `v3` has no `core/` package).
Creating it in T1 would be a second repo change (core version bump +
`api.txt` regen per core AGENTS). Recommendation: **drop from T1**;
topology dispatch lives in `train/dist.py` (it *is* the startup dispatch).
If manager wants caps.py, scope it as its own task.

**R7 Probe placement vs journal/build entry points.** Design P6 puts probe
JSON in the `start` record (`trainer.py:424-453`), but P5 refusals must
precede `build()` (`:312`) and the claim sits in `__init__` (`:118-124`),
before any journal exists (opened `:290`). Also `build()` is callable
directly (docstring `:172-174`; bench `:110`) bypassing `_run_loop`.
Only choke point covering CLI + bench + tests: `Trainer.__init__` after
device resolve (`:130-133` region). T1 therefore returns/stores
`self.topology`; journal writes are T5's job. Design T1 row "journal probe
JSON" overclaims for T1 alone — split it to T5.

**R8 UUID source simpler than design.** Design B5 proposes ctypes
`cuDeviceGetUuid`; `tools/rent_bench/probe_gpu.py:77` already reads
`props.uuid` (getattr-guarded). Use torch property first, ctypes/hostname
fallback only if `None` on target driver (verify at P1 on MTS + local).
Also note `CUDA_VISIBLE_DEVICES` remapping: design v1 forbids it (B5), but
P0 must then refuse a launch where `LOCAL_RANK >= device_count()` post-
visibility — P1 inventory does this if sized from `torch.cuda.device_count()`.

**R9 LOC optimism.** 220 recount in §B lands 235-260 honest. Ping-pong all
ordered pairs (`:394-396` style) is O(world²) probes; ring-only (successor
ping-pong) keeps P4b at ~20 LOC and matches latency purpose. Thresholds
themselves are DESIGN/UNKNOWN until T8 measures (local PCIe BW unknown,
design `:416-419`) — T1 implements probe + refusal, never tunes numbers.

**R10 Bench double-init.** `ddp_bench.py:90` inits the process group itself
before constructing `Trainer`; with probe in `__init__` (R7) reusing bench
main as-is double-inits. T7 retires bench into gates; until then T1 tests
must not route through bench `main()`.

**R11 Trainer anchor drift (cosmetic but real).** Design cites trainer
`:766` tok_s (now `:756`), `counters.check` `:736-737` (now `:727`), cadence
save `:968-992` (now `:962`), freeze call `:217-219` (now `:218-220`).
Step/graph anchors exact (hash-verified). Implementer: trust this prep's
`v3` anchors, re-grep before editing (integration may move again).

**R12 NCCL init hang surface.** `init_process_group("nccl")` (`:397-399`)
with default env:// needs `MASTER_ADDR/PORT` (torchrun provides); a missing
peer otherwise hangs to the 30-min default timeout, not a fast `LoudError`.
T1: pass explicit `timeout=timedelta(minutes=5)` at probe init, chain
exceptions (`raise LoudError(...) from e`) naming backend + missing env keys.
Design silent; 3 lines.

**R13 Other host reads at world>1.** SFT mass read `float(masses.sum())`
(`step.py:119-127`) is rank-local — covered by B10 SFT refusal in T3
(trainer bundle, config-visible: `config.data.kind == "sft"`), not by step.
`torch_compile` arm (`trainer.py:378-381`, wraps `model.loss`) is safe under
manual sync (sync sits after backward) — verified non-site. `loop_depth_sampling`
randint (`trainer.py:547-554`, CPU-tensor draw) is B9-refused (config-visible).

## H. Estimated LOC per file (src delta; tests separate)

| File | Design | Prep estimate | Notes |
|---|---:|---:|---|
| `train/dist.py` (new) | +220 | **+235-260** | §B; CPU-green via pure helpers |
| `train/step.py` (T2) | part of +70 | +45±10 | §C steps 1-6 + sync_checks refusal |
| `train/trainer.py` (T1 thread + T2/T3/T5/T6) | T2/T3/T5/T6 shares | +110±20 total | topology/device/claim threading ~20 (T1, unbudgeted in design), freeze-router ~10, refusals ~6, journal/ckpt/counters ~70, budget ~15 |
| `train/graph.py` (T3) | part of +50 | +12 | §D.1 |
| `train/gpulock.py` (T4) | +45 | +30 | §E |
| `preflight.py` (T4, missed by design) | — | +10 | §E CLAIM consumer |
| `train/resume.py` (T3) | part of +50/pipeline | +8 | `_draws_randomly` arm threading (R5) |
| `data/bin.py` (T6) | part of +45 | +20 | `batch_slice`; anchors `bin.py:65-66, :88, :119` |
| `config_validate.py` | 0 | **0** | explicit non-site (§D.3) |
| `core/caps.py` | in T1's 220 | **0 (dropped, R6)** | would be core-repo task if revived |
| **v1 total (T1-T6)** | ≈520 | **≈400-460** | design total was padded; prep recount excludes caps + double-counted refusal bundle |
| Tests | ~250 | ~270 | `test_dist.py` ~180 new + gpulock/graph/step additions |

Frozen-component note for B11 (T2): `freeze.apply(model, name)`
(`freeze.py:42-75`) pattern-freezes *everything* non-matching — it cannot
freeze only the inert router. Implementer adds a pattern or post-applies
`requires_grad_(False)` on router params after `apply("all")`-equivalent at
`trainer.py:218-220`. Router param identity at `moe_experts==1`: confirm
against `model/moe.py` at T2 time (prep did not verify router storage).

## I. First-file readiness

`train/dist.py` is greenfield: implementable today, no T2-T6 code required,
world=1 no-op keeps every existing test green by construction. Blockers are
decisions, not code: **R1** (cap/flag order + §3 claim scope), **R5** (bnb
arm refused; post-build SR check), **R6** (drop caps.py), **R3b** (presence
assertion). With provisional answers in §G recommendations, T1 can start
immediately; real 2-rank launch additionally needs T4 (+preflight) and T2.

## Appendix: `train/dist.py` core sketch (≤60 lines, not copy-paste final)

```python
"""Topology probe + manual grad sync (WAVE2-DDP §0/§2). World=1 disables collectives."""
from __future__ import annotations
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence
import torch
import torch.distributed as dist
from dormouse_core.errors import LoudError
__all__ = ["GradSync", "Topology", "probe_topology", "resolve_topology"]
@dataclass(frozen=True)
class Topology:
    world_size: int; rank: int; local_rank: int
    device: torch.device; backend: str  # "nccl" | "none"
    device_key: str = ""
    probe: dict[str, Any] = field(default_factory=dict)
    def as_dict(self) -> dict[str, Any]:
        return {**self.probe, "world_size": self.world_size, "rank": self.rank,
                "local_rank": self.local_rank, "device": str(self.device),
                "backend": self.backend, "device_key": self.device_key}
def resolve_topology(env: Mapping[str, str] | None = None) -> Topology:  # P0
    env = os.environ if env is None else env
    keys = ("WORLD_SIZE", "RANK", "LOCAL_RANK")
    if not any(k in env for k in keys):
        return Topology(1, 0, 0, torch.device("cpu"), "none")  # device fixed by trainer
    missing = [k for k in keys if k not in env]
    if missing:
        raise LoudError(f"partial torchrun env: missing {missing}", "launch via torchrun")
    try:
        world, rank, local = (int(env[k]) for k in keys)
    except ValueError as e:
        raise LoudError("non-integer torchrun env", "set WORLD_SIZE/RANK/LOCAL_RANK to ints") from e
    if not (0 <= rank < world):
        raise LoudError(f"rank {rank} outside world {world}", "check the torchrun launch")
    if world > 1 and env.get("DORMOUSE_ALLOW_SHARED") == "1":
        raise LoudError("DORMOUSE_ALLOW_SHARED=1 at world>1", "per-device gpulock owns the bypass")
    return Topology(world, rank, local, torch.device(f"cuda:{local}"), "nccl" if world > 1 else "none")
def probe_topology(topo: Topology) -> Topology:  # P1-P4,P6 bodies: §B rows 3-9
    return topo
class GradSync:  # one flat fp32 buffer; caller ran scale_grads + pre-scrub (T2 order)
    def __init__(self, params: Sequence[torch.nn.Parameter], *, enabled: bool, world: int,
                 device: torch.device, all_reduce: Callable[[torch.Tensor, str], None] | None = None):
        self.params, self.enabled, self.world = list(params), enabled, world
        self._ar = all_reduce or (lambda t, op: dist.all_reduce(t, op=getattr(dist.ReduceOp, op)))
        self.flat = torch.zeros(sum(p.numel() for p in params), dtype=torch.float32, device=device)
    def sync_(self) -> None:
        if not self.enabled: return
        with torch.no_grad():
            off = 0
            for p in self.params:  # grad None: presence asserted by caller (R3)
                n = p.numel(); seg = self.flat[off:off + n]
                seg.copy_(p.grad.reshape(-1) if p.grad is not None else 0.0); off += n
            self._ar(self.flat, "SUM"); self.flat /= self.world; off = 0
            for p in self.params:
                n = p.numel()
                if p.grad is not None: p.grad.copy_(self.flat[off:off + n].view_as(p.grad))
                off += n
    def sync_min_flag(self, local_ok: torch.Tensor) -> torch.Tensor:
        if not self.enabled: return local_ok
        flag = local_ok.to(torch.float32).reshape(1); self._ar(flag, "MIN")
        return flag.reshape(()).to(local_ok.dtype) > 0.5
```

## B-ddpt1 scope/LOC audit (2026-12-13)
- HEAD churn 6e071eb→9877ebc during audit, all descendants of 1054289; `dist.py`+`test_dist_t1.py` untracked in every snapshot, absent from `git diff 1054289 HEAD`.
- Tree: 23 M + 8 other untracked tests + `openspec/`,`v3/` = parallel agents; T1 scope exactly `?? src/dormouse_train/train/dist.py`+`?? tests/test_dist_t1.py`. M1 isolation: `git diff HEAD -- step.py graph.py eightbit.py` (276 lines) has 0 GradSync/Topology/dist-import hits.
- LOC recount: dist.py 369 total/316 non-blank/275 code-only (314 non-comment −39 docstring) — matches claim 369/316/275; test file 288 total.
- Overage vs prep 235–260 (+15 over top, +40 over bottom): `__all__` L34–52 (19 lines, 17 names vs sketch 1 line), presence-SUM L324–336 (~13), range checks L116–119 + L261–265 (9) — all present, sizes explain most excess.
- Imports L22–32: stdlib + `torch`/`torch.distributed` + prep-sanctioned `dormouse_core.errors.LoudError` only; no other deps.
- No import-time PG init: sole `init_process_group` L170 inside `init_group`, guarded `world>1 and not is_initialized` L165; no module-level call (grep).
- Ruff `dist.py`+test: PASS (`All checks passed!`); mypy spot exceeded 40s, killed — not verified.
- **Verdict: PASS B-ddpt1** (scope/LOC only; HEAD churn + mypy-pending noted).

## RE-DEBUGGER A (semantics/collectives) — DDP T1 integrated audit 2026-12-13
- Tests (wt-v3, threads≤2): `pytest tests/test_dist_t1.py -q` → 26 passed in 5.93s, exact vs 26 claim, no skips shown.
- World=1 own probe (`/tmp/opencode/ddp_t1_probe_a.py`, no PG): resolve({})+resolve(world=1 env)+init_group no-op (`is_initialized=False`); disabled GradSync with exploding fake: grads/data_ptr unchanged, MIN returns same object, checksum==hand 3.0 and self-consistent; enabled+identity-fake also identity.
- Fake 2-rank own PeerFake: [1,3]+peer[3,5]→[2,4], 2D exact, bf16 case fp32-flat max rel err 0.0 (≤1e-6; bf16 grad 0.200195 vs fp32 mean 0.200049), storage ptr unchanged (`copy_` dist.py:352), calls [SUM presence, SUM flat]; presence asymmetry BOTH directions → LoudError "grad presence differs across ranks" (dist.py:333-336).
- Refusal: `refuse_graph_distributed(2/3,cuda_graph=True)` LoudError "collectives cannot live inside a captured replay" (dist.py:246-252); world=1/graph-off pass. Sites exist integrated: graph.py:89 `_refuse` called :198 (GraphStep:131, no `distributed` param yet), trainer.py:298-314 refusal block, GraphStep ctor trainer.py:471-481; helper unwired (0 hits in trainer/step/graph) = T3 scope per dist.py:247.
- Formulas: bw hand1 N=2, 1e8B/4ms=25.0 exact; hand2 N=3, 99999999B/3ms=44.444444 (Fraction-checked); pingpong dist.py:243 `elapsed/10*1e6`, hand 3.7ms→370µs (`latency_verdict`=refuse), live exchange untested by no-PG constraint; fresh subprocess: `probe_allreduce_bw=={}`, `probe_pingpong=={}`, `is_initialized()==False`.
- Docstring: R1 flag-first (dist.py:7-13) + R5 SR-seeding (:15-17) present; R6 caps-drop absent from docstring but done by absence (no `caps.py` under wt-v3/src; dispatch = Topology dist.py:74/`resolve_topology`:98). Trace: caller `local_ok` pre-scrub → scrub → `sync_()` (:320 assumes pre-scrub ran) → `param_clip` (absent from GradSync code) → `sync_min_flag`:355-361 consumes `local_ok`; enforcement deferred to T2 ("not wired here" :7), consistent.
- ISSUE A1 MEDIUM semantics: `probe_topology(world=1, cuda:0)` on this host raises heterogeneous (RTX 5060 Ti + 5070 Ti) at dist.py:266-267 before the world>1 guard :272 — breaks world=1 no-op for cuda topology on mixed hosts (inventory = all visible devices); no-env/cpu path unaffected; currently unwired in trainer.
- ISSUE A2 LOW footgun: `GradSync(enabled=True, world=1, real collective).sync_()` raises torch ValueError (uninitialized PG): dist.py:319-321 guards only `enabled`, `world` ignored there. Contract requires `enabled=False` at world=1 (dist.py:4-5), so doc-consistent but unguarded.
- LOW notes: presence LoudError names no param/index (dist.py:333-336); presence `torch.equal` is a host read/step (dist.py:332, acknowledged ponytail :331, pack into MIN flag in T2); prep-F13 no-host-read test absent from the integrated 26.
- Verdict: ISSUES A-ddpt1 (A1 medium world=1-cuda probe refusal; all fake-collective semantics, formulas, MIN/checksum identity and refusal verified exact; real PG/CUDA collectives untested by constraint).

## A1 A2 microfix — DDP T1 re-debug A (2026-12-13, wt-v3, no commit)
- A1 MEDIUM fixed: `probe_topology` dist.py:257-260 early-returns at `world_size<=1` before inventory/`check_homogeneous`/peer/PG (pre-fix raised heterogeneous RTX 5060 Ti + 5070 Ti on this host; post-fix returns world=1/backend none/single cuda:0/hostname device_key/empty probe, mirroring `resolve_topology` world=1 shape). World>1 path below unchanged.
- A2 LOW fixed: `GradSync.sync_` dist.py:326 and `sync_min_flag` dist.py:362 guard `world<=1` regardless of `enabled` (identity NO-OP before any backend call; MIN returns the same object, checksum = grad sum). `enabled=False` path unchanged.
- Tests appended (+2, fake collectives only, no PG init): `test_probe_topology_world1_cuda_noop_on_mixed_host` (direct `Topology(cuda:0)` per existing patterns — the short-circuit touches no CUDA) and `test_gradsync_world1_enabled_no_collective_identity` (exploding fake proves no collective call; real-default backend also identity).
- Gates (wt-v3, threads≤2): `pytest tests/test_dist_t1.py -q` → 28 passed in 3.06s (26+2 exact); ruff check + format clean on both files; mypy `dist.py` clean. Post-fix probe: PG `is_initialized=False`, grads `[1.0, 3.0]` unchanged, checksum 4.0.
- Scope: only `src/dormouse_train/train/dist.py` (+4 net lines, 369→373) + `tests/test_dist_t1.py` (+37, 288→325) in wt-v3; no commit.

## RE-VERIFY A (post-microfix) — DDP T1 @9df7ffb, integrated wt-v3 (07d87ea; dist/test identical to 9df7ffb) 2026-12-13
- Tests (threads≤2): `pytest tests/test_dist_t1.py -q` → 28 passed in 2.70s, 0 skipped; collect-only 28 exact incl. `test_probe_topology_world1_cuda_noop_on_mixed_host`, `test_gradsync_world1_enabled_no_collective_identity`.
- Lines: A1 early-return `dist.py:257-260` (`world_size<=1` before inventory/homogeneous/peer/PG); A2 identity `sync_` `dist.py:326`, `sync_min_flag` `dist.py:362` (world≤1 regardless of `enabled`).
- Own probe (`/tmp/opencode/ddp_t1_reverify_post.py`, threads=2, `is_initialized()==False` throughout): host RTX 5070 Ti + 5060 Ti confirmed; `probe_topology(Topology(1,0,0,cuda:0,"none"))` → world1/backend none/cuda:0/host.0/probe{} NO raise; same world=2 call still LoudError heterogeneous pre-PG.
- GradSync own probe: world=1 enabled=True exploding fake → 0 backend calls, grads/data_ptr unchanged, `sync_min_flag` same object, checksum 4.0; real-default backend also identity; enabled=False (w1+w2) unchanged, empty flat, no calls.
- World>1 refusals own-probed pure/fake (no PG): graph-distributed, mixed-homogeneous, ALLOW_SHARED@w2, presence-asymmetry — mirroring `test_refuse_graph_distributed`, `test_check_homogeneous_mixed_refuses_uniform_passes`, `test_resolve_shared_bypass_refuses_at_world2_only`, `test_grad_sync_presence_asymmetry_refuses`.
- Verdict: PASS-A1A2-CLOSED (fake collectives only; real PG/CUDA collectives untested by constraint). No wt-v3 edits, no commit.

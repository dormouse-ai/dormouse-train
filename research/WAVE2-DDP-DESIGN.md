# WAVE2-DDP-DESIGN: DDP correctness for the v3 engine, multi-GPU

Date: 2026-12-13. Docs only; no code edits, no runs, no GPU. Reads/greps only,
CPU threads ≤2.

Targets: several H100 at MTS Cloud (primary) + local 2× consumer cards
(RTX 5070 Ti / RTX 5060 Ti, dev only).

Inputs read this session:

- `train/research/TWO-GPU-DDP.md` — the 18-finding audit of the 191M trainer
  (3 critical, 4 high, 8 medium, 3 low; `TWO-GPU-DDP.md:17-36`) plus the
  bench-proven minimal path (`TWO-GPU-DDP.md:44-66`) and
  `train/tools/ddp_bench.py`.
- `train/research/ENGINE-V3-BLUEPRINT.md` — **no distributed section exists**
  (grep for `distribut|DDP|all.?reduce|collective|world_size` returns one hit,
  the word "in-distribution" at `ENGINE-V3-BLUEPRINT.md:238`). Distributed
  design in the blueprint era lives in `MTS-H100-ENGINE.md` §2-3 instead; this
  doc is the concrete, code-anchored version of that sketch.
- `train/research/MTS-H100-ENGINE.md` — topology probes T1-T10 (`:84-95`),
  picks per model class (`:124-128`), P0 fixes C1-C8 (`:177-193`), scaling
  gate (`:63`, `:153-170`), fault tolerance (`:256-315`).
- Code, read-only: `wt/v3-m7-trainer/src/dormouse_train/` (M7 trainer) and
  `wt-v3/src/dormouse_train/` (M1 step/graph). Verified by `diff -q`:
  `trainer.py` and `gpulock.py` are byte-identical in both trees, so trainer
  anchors below apply to both. `step.py`, `graph.py`, `model/quant.py`,
  `optim/eightbit.py` differ; differences are tagged `[wt-v3]` / `[m7]`.

**Baseline decision (binding for everything below): the v3 step semantics are
the `[wt-v3]` ones** — device finite-mask, cap-first, zero host reads in the
hot path (`wt-v3/.../train/step.py:3-32` docstring, `:169-198` body). The
`[m7]` eager step still branches on a host `bool()` (`[m7] step.py:157-175`)
and returns early on a bad batch (`[m7] step.py:171-175`); that arm is the
pre-fix oracle shape, not the design baseline. Where the two trees disagree
on order, this doc names the `[wt-v3]` order as THE order.

Labels: **MEASURED** (repo anchor), **DESIGN** (this doc's decision),
**UNKNOWN** (probe in §2 resolves it; nothing invented).

## 0. Mechanism pick (read this first)

**DESIGN: manual gradient allreduce at one named point in the step, not
`torch.nn.parallel.DistributedDataParallel`.** One flat, preallocated buffer
holds every trainable gradient (regular + ternary scales); after backward and
`scale_grads`, every rank allreduces-mean that buffer, then the rest of the
step (cap, finite mask, global clip, optimizer) runs identically per rank.

Why not torch DDP (this supersedes MTS C1's LossWrapper framing,
`MTS-H100-ENGINE.md:179`):

- Torch DDP fires reducer hooks *during* backward. A captured graph replays
  kernels only, so no hook ever fires at replay (`TWO-GPU-DDP.md:22`). Manual
  collectives sit *between* replay and optimizer, which is the only placement
  that can ever coexist with the captured fwd/bwd body (MTS C4,
  `MTS-H100-ENGINE.md:182`) — see B4.
- Scales need a hand collective under either mechanism (B2). Manual sync puts
  scales in the same flat buffer as every other grad: one collective, one
  ordering proof (§3), no second mechanism.
- The `model.loss` bypass (B1) is a torch-DDP-only disease: with no hooks to
  bypass, calling `model.loss(x, y)` directly (`[wt-v3] step.py:143-148`,
  `[m7] step.py:122-127`) is harmless. The blocker class dissolves instead of
  being wrapped.
- Cost, stated plainly: no overlap of sync with backward in v1. At 191M
  params the grad traffic is ~0.4-0.8 GB/step (`TWO-GPU-DDP.md:98-100`),
  tens of ms on PCIe against a ~180 ms step; on NVLink-class H100 fabric at
  the §2 thresholds it is noise. Bucketed overlap is a measured-later
  optimization, not a v1 correctness requirement.

World=1 is the same code with a singleton process group: collectives are
identity on the same device tensors (MTS §2.2, `MTS-H100-ENGINE.md:132-139`).
No runtime mode switch, no second step implementation — topology dispatch at
startup only (`core/caps.py` allowlist home, `MTS-H100-ENGINE.md:45`).

## 1. Blocker-by-blocker fix plan

Severity letters per `TWO-GPU-DDP.md:17-36` (C = silently wrong training,
H = hang/refusal/corruption, M = wrong numbers or wasted work).

| # | Sev | Blocker | Fix site (current anchors) |
|---|-----|---------|------------------------------|
| B1 | C | `model.loss` bypasses `nn.Module.__call__` hooks | Dissolved by §0 pick; no wrapper. Regression test asserts sync does not depend on call path |
| B2 | C | Ternary scale grads assigned post-backward, never synced | `scale_grads` stays local; scales already in flat buffer, synced with all grads (§3 proof) |
| B3 | C | Rank-local finite guard → divergent skip/step | MIN-allreduce device flag before mask (§1.B3) |
| B4 | H | CUDA graph cannot carry collectives | Refuse capture at world>1 in v1, named sites B4; split-body DEFERRED (§6) |
| B5 | H | One global gpulock refuses rank>0 | Per-device claim files keyed by driver UUID (B5) |
| B6 | H | Journal: every rank appends to one `run.jsonl` | Rank0-only canonical journal; per-rank files DEFERRED to sharded phase |
| B7 | H | Checkpoint: every rank writes, prefix hazard | Rank0-only save of raw model; resume loads same file on all ranks |
| B8 | M | Counters checked per rank → one-rank `MissingReport` hang; `tok_s` under-reads | Synced check (MIN flag + union names); `tok_s` scope labelled, ×world derived field |
| B9 | M | Stateful buffers diverge (`balance_bias`, keystore, slots, tape) | Refuse those arms at world>1 in v1 (named refusals, B9) |

Plus carried items folded into the same tasks: stochastic-rounding RNG drift
(§3, B-SR), data window sharding + token-budget halving (B10), inert router
under `moe_experts=1` (B11), heterogeneous-card rule (§2).

### B1 — loss path (C)

Current: `[wt-v3] train/step.py:143-148` and `[m7] train/step.py:122-127` both
call `model.loss(...)` directly (`model/model_loss.py:53-62`, a method on
`DormouseModel`, `model/model.py:71`), never `model(x)`. Under a torch-DDP
wrap nothing would sync (`TWO-GPU-DDP.md:19`).

DESIGN (§0): no wrapper needed under manual sync. The sync point is explicit
code in the step, downstream of every loss call form (eager loop, graph body,
accum micro-batches). If a future change reintroduces torch DDP, the
LossWrapper from the bench (`tools/ddp_bench.py:51-59`) is the named fallback
and must land in the same change. Gate: unit test where per-rank losses are
deliberately different and grads after one step equal the hand mean — this
test passes identically whether loss was called via `__call__` or directly,
which is the point.

### B2 — ternary scale grads (C)

Current: deferred STE returns `(grad, None, None)` to the scale
(`[m7] model/quant.py:164-173`); `scale_grads` later assigns
`scale.grad = (shadow.grad * code).sum(...)` under `no_grad`
(`[m7] model/quant.py:402-431`, assignment `:429`;
`[wt-v3] model/quant.py:341-379`, stash branch `:367`, `grad*code` branch
`:377`). Called after backward at `[wt-v3] step.py:157` / `[m7] step.py:135`,
inside `with quant.deferred_scale():`. DDP reducer never sees these tensors'
grads (`TWO-GPU-DDP.md:20`); the bench hand-syncs them
(`tools/ddp_bench.py:160-168`).

DESIGN: keep `scale_grads` exactly local and pre-sync (ordering proof §3 —
local-first is required for the stash branch). Scales are ordinary
`nn.Parameter`s (`[m7] model/quant.py:463`), so they are already members of
the step's flat grad buffer (§0): one allreduce-mean covers shadow grads,
scale grads, stash-derived scale grads, embed/head, norms. No second
collective, no bench-style cat-per-step: the flat buffer is allocated once at
build (pattern precedent: EMA fused tables keyed at build,
`train/ema.py:69-78` per audit; `PerParamClip` flat reference buffer,
`train/gradclip.py:60-62`).

Placement inside the step (THE order, `[wt-v3]` semantics):

```
zero_grad → prepare codes → fwd/bwd per micro-batch (deferred)
  → scale_grads(model)                      [local; stash consumed locally]
  → capture local finite flags (pre-scrub)  [loss finite & every |g| finite]
  → local nan_to_num_ on every grad         [scrub BEFORE sync, see B3 note]
  → ALLREDUCE-MEAN flat grad buffer         [the one sync point]
  → param_clip()                            [synced grads ⇒ identical refs]
  → ALLREDUCE-MIN finite flag (device)      [B3]
  → whole-step mask mul (1-or-0)            [device arithmetic, no branch]
  → clip_grad_norm_                         [synced grads only, TWO-GPU #12]
  → optimizer.step()                        [SR inside; §3]
```

Anchors for the existing pieces this inserts between:
`[wt-v3] step.py:131-157` (prepare→backward→`scale_grads`),
`[wt-v3] step.py:164-172` (`grads` list + cap-first), `:186-198` (device mask
+ `_scrub` + clip + step), `_scrub` at `[wt-v3] step.py:52-60`.
`[m7]` equivalents: `step.py:111-141`, `:149-156`, `:165-177`.

B3 NaN note, load-bearing: scrub (`nan_to_num_`) must run **before** the
allreduce, or one rank's NaN poisons every rank's mean (SUM propagates NaN).
Local flags are captured pre-scrub (`[m7] graph.py:316-318` states why: the
scrub would hide the bad batch). A bad rank then contributes exact zeros to
the mean and the synced MIN mask zeroes the whole step anyway — same
whole-step semantics as single-rank `[wt-v3]`, no NaN ever on the wire.

### B3 — rank-uniform finite decision (C)

Current `[wt-v3]`: device mask, no host branch, bad iff loss non-finite OR
any post-cap grad non-finite (`step.py:186-194`), scrubbed grads still step
the optimizer on zeros (`step.py:196-198`; docstring `:19-29`). This is
already rank-uniform *in shape* — the only rank-local input is each rank's
own loss/grads. Current `[m7]`: host `bool()` (`step.py:164-170`) then early
return skipping `optimizer.step()` (`step.py:171-175`) — the divergent form
(`TWO-GPU-DDP.md:21`).

DESIGN: adopt `[wt-v3]` device semantics as THE semantics (baseline decision,
head of doc). The mask input becomes `local_finite & (MIN-allreduced
local_finite)`, a device tensor; `_scrub` consumes it unchanged
(`[wt-v3] step.py:52-60`). No `.item()`/host read in the hot path (bench form
at `tools/ddp_bench.py:175-178` reads `flag.item()` — acceptable in a bench,
refused in engine hot files by the sync gate,
`ENGINE-V3-BLUEPRINT.md:312-324`). `bad_steps` (`[wt-v3] step.py:194`)
becomes the synced count, so journal `nan_guard` deltas are rank-identical.

### B4 — CUDA graph vs collectives (H)

Current: `_body` captures H2D + zero_grad + codes + fwd + bwd +
`scale_grads` + cap/mask/clip in one replay
(`[wt-v3] graph.py:228-274`: loss `:246`, backward `:249`, `scale_grads`
`:250`, cap `:253-254`, mask+scrub `:259-269`, clip `:270`;
`[m7] graph.py:281-330` same shape, mask before cap `:314-325` — order
discrepancy flagged, `[wt-v3]` order wins). Replay runs kernels only
(`[wt-v3] graph.py:449`, `[m7] graph.py:445`); optimizer is already outside
for the 8-bit body-only arm (`[m7] graph.py:186-189,:446-448`;
`[wt-v3] graph.py:450-451`).

DESIGN v1: **refuse capture when world>1, loudly, at three named sites**
(same refusal style as existing load refusals):

1. `train/graph.py::_refuse` (`[wt-v3] :88-127`, `[m7] :125-164`) — add a
   `distributed: bool` parameter (call site `[wt-v3] graph.py:175`,
   `[m7] graph.py:222` passes it) refusing with the reason "collectives
   cannot live inside a captured replay; run eager at world>1".
2. `train/trainer.py:_run_loop` refusal block (`:294-310`, beside the
   existing `cuda_graph`+SFT/optimizer/accum refusals) — refuse
   `cuda_graph=True` with world>1 before `build()`.
3. `config_validate.py` — no world knowledge there; do NOT add a config-level
   check that cannot see topology. (Existing graph refusals there,
   `[m7] config_validate.py:452-454,:653-655,:830-843`, stay world-blind.)

Consequence stated plainly (from the audit verdict, `TWO-GPU-DDP.md:127-138`):
eager DDP at world=2 must beat ~1.44× eager scaling (measured graph-over-eager
factor on 1.9B, `research/GRAPH-1.44.md` via `TWO-GPU-DDP.md:91-93`) just to
match one graph card. That is a *scaling* bar (§5), not a correctness bar —
correctness ships eager first. The split-body design (capture ends after
`scale_grads`; sync+cap+mask+clip+optimizer outside replay) is the MTS C4
sketch (`MTS-H100-ENGINE.md:182`) and is **DEFERRED** to a gated follow-up
(§6, T9) because it changes the capture contract: `_body` today includes
cap/mask/clip (`[wt-v3] graph.py:251-270`), counters-per-replay reporting
assumes them inside (`[m7] graph.py:449-508`), and replay determinism must be
re-proven. Ship order: eager correctness → measured scaling → split-body
only if the §5 gate fails on graph-loss grounds.

Per-step collective placement (eager v1), exhaustive — these are ALL the
collectives in the hot path: (1) flat grad allreduce-mean (B2), (2) finite
flag allreduce-MIN (B3). Boundary-only collectives (eval loss reduce, counter
check, §5) are listed in B6/B8 and never per-step.

### B5 — per-device gpulock (H)

Current: one global claim file `~/.dormouse-gpu-holder`
(`train/gpulock.py:30`), `claim()` at `:114-152` refuses any second holder,
bypass `DORMOUSE_ALLOW_SHARED=1` at `:122`. Call site
`train/trainer.py:118-124` (claim before allocation, after device resolve
`:122`). Rank 1 under torchrun dies here (`TWO-GPU-DDP.md:23`).

DESIGN: claim path becomes per-device:
`~/.dormouse-gpu-holder.<device-uuid>` where uuid is the driver UUID read once
at startup (`cuDeviceGetUuid` via ctypes — no new dependency; `ponytail:`
fallback key `<hostname>.<local_index>` if the driver call fails, marked in
code). `claim(out_dir, device)` gains the resolved device (trainer passes
`self.device` after `:130-133` resolution, not the raw string at `:122`).
Each rank claims exactly its own card; a foreign trainer on the same card
still refuses with pid/age (`gpulock.py:77-111` unchanged). Launcher contract:
rank r runs on `cuda:{LOCAL_RANK}` with no `CUDA_VISIBLE_DEVICES` remapping
in v1 (see B10/§2) so local index = claim key deterministically.

Refusal: world>1 with `DORMOUSE_ALLOW_SHARED=1` set → `LoudError` at
preflight (the bench bypass is not shippable, `TWO-GPU-DDP.md:149-150`).
World=1 behaviour byte-identical to today.

### B6 — journal rank0-only (H)

Current: every process opens the same `out/run.jsonl`
(`train/trainer.py:289`, `Journal.open` core `journal.py:71-78` loads existing
records — concurrent opens interleave, `TWO-GPU-DDP.md:24`), writes at
`:423,:453,:758,:921,:1002,:1020` and gate/eval sites.

DESIGN v1: rank0 owns the canonical journal. Ranks>0 construct a no-op
journal shim (same `write/flush/begin/close` surface used at
`trainer.py:58-64,:289-290,:353`) so the ~15 write sites need no branching.
The `start` record (`trainer.py:423-452`) gains `world_size`, `rank: 0`,
device list; `tok_s` (`trainer.py:766`, per-rank tokens/step_s,
`TWO-GPU-DDP.md:27`) is journalled as-is **plus** derived `tok_s_world =
tok_s * world_size` valid only under the equal-per-rank-tokens contract
(§2 heterogeneous rule); `counters=` snapshot in the eval record
(`trainer.py:948`) gains `counters_scope: "rank0"`.

Boundary loss: rank0's local loss is not the global loss. At the existing
boundary read (`trainer.py:699-737`) rank0 allreduces
`(loss * tokens)` SUM and divides by total tokens — one boundary collective,
hot path untouched (R3/R5 boundary rule,
`ENGINE-V3-BLUEPRINT.md:257-276`). Eval itself stays all-rank in v1 (same
heldout windows every rank, `data/bin.py:109-122`; duplicate compute at
boundaries is waste, not incorrectness — optimisation DEFERRED), rank0
journals it. `gate.check` (`trainer.py:809-810`) runs on all ranks (trip
decision uniform given synced weights); only rank0's journal writes occur.

### B7 — checkpoint rank0-only (H)

Current: `save()` unguarded (`train/checkpoint.py:162-270`; payload
`:186-211`, `param_names` `:197`, directory flock `:218-220` serialises but
every rank writes a full copy, `TWO-GPU-DDP.md:25`). Call sites
`trainer.py:532-545` (stop-save) and `:968-992` (cadence save).

DESIGN v1: only rank0 calls `save()`, with the **raw** model (manual sync has
no wrapper, so the `module.` prefix hazard cannot occur; assert this in the
test). Rank0's `rng_state()` (`checkpoint.py:143-152`) is the saved RNG —
valid under DDP only because §3 makes rounding RNG-free per (step, param) and
B9 refuses the remaining per-step RNG drawer (`loop_depth_sampling`,
`trainer.py:546-553`). Resume: every rank loads the same `ckpt.pt`
(`train/resume.py:211` load, `:239` `load_state_dict`); `_RESUME_KEYS`
(`resume.py:130-138`) gains topology keys (`world_size` is a *launch* fact,
not a resume key — resume at a different world than saved is legal for a
replica checkpoint and must NOT refuse; record both in journal).

Sharded per-rank checkpoint files + manifest (MTS §5.1,
`MTS-H100-ENGINE.md:260-273`) are **DEFERRED**: v1 replica state is one file,
≤3B fits the design point, and B7's correctness does not depend on sharding.

### B8 — counters uniformity (M)

Current: plain per-process dict counters (core `counters.py:44-111`;
`check()` `:90-94` raises `MissingReport` from local zeros). Called at
`trainer.py:736-737` (boundary). A mechanism zero on one rank's shard raises
there only; survivors hang at the next collective (`TWO-GPU-DDP.md:27`).

DESIGN: at the same boundary, before `check()`: per-rank silent-list →
device flag (1 if silent empty else 0) → allreduce-MIN → if 0, allgather the
silent name lists (boundary-only, tiny) and every rank raises `MissingReport`
with the **union**. Production mechanisms are counted unconditionally per step
(`train/wiring.py:60-65` nan_check, `:72-77` ternary_ste_bwd, `:84-89`
param_clip) so uniformity holds by construction for shipped arms; the synced
check is the guard for data-dependent arms, which B9 mostly refuses anyway.

PerParamClip references are per-rank running averages
(`train/gradclip.py:184-204`); after B2 sync the peaks are rank-identical, so
references evolve identically from identical seeds — no sync needed for clip
state itself, but the checkpointed `clip.state()` (`gradclip.py:223-233`) is
saved by rank0 only (B7), which is exact under this argument. EMA
(`trainer.py:653-662`) likewise folds synced post-step weights; rank0's copy
is the checkpoint copy (`TWO-GPU-DDP.md:31`).

### B9 — stateful buffers: refuse in v1 (H for experts>1, M otherwise)

Current: MoE `balance_bias/expert_hits/pending_hits` buffers
(`model/moe.py:71-76`), updated from local counts (`moe.py:92-109`, added to
routing logits `:115`); keystore/slots/tape similar (`TWO-GPU-DDP.md:26`).
With manual sync there is no `broadcast_buffers` — buffers simply diverge.

DESIGN v1 refusals at world>1 (startup, named, same style as B4 sites):
`moe_experts>1`, keystore on, slots on, tape on, `loop_depth_sampling` on
(per-step `torch.randint`, `trainer.py:546-553` — also an RNG-uniformity
breaker, §3). Production 191M has `moe_experts=1`, where the fastpath never
reads router/bias (`TWO-GPU-DDP.md:26`), so v1 covers the production shape.
Syncing `pending_hits` (allreduce before `update_balance`) is the named
upgrade path inside §4's DEFERRED expert work, not v1.

### B10 — data sharding + token budget (M)

Current: `TokenBin.batch(step, batch, span, seed)` draws starts from
`default_rng([seed, step])` (`data/bin.py:43-47`, `:103-104`); trainer window
= `step*accum + micro` (`trainer.py:602`), `prefetch` same RNG (`:595-597`).

DESIGN (MTS §6 draw-slice, `MTS-H100-ENGINE.md:320-331`): global draw at
window w = first `world*batch` starts from `default_rng([seed, w])`; rank r
takes rows `[r*batch, (r+1)*batch)`. Implement as
`TokenBin.batch_slice(step, batch, span, seed, rank, world)` drawing the full
start array and slicing numpy-side before `np.stack` (`bin.py:105`) — no
world-sized tensor materialised. `prefetch` gains the same slice args.
Union over ranks ≡ single-GPU global batch at `batch*world`, **bitwise**
(the bench's `step*world+rank` scheme, `tools/ddp_bench.py:145`, is NOT this
— statistically comparable only, `TWO-GPU-DDP.md:32`).

LR/tokens: `step_budget` (`trainer.py:153-163`) counts tokens per *global*
step: multiply per-step tokens by `world_size`. At fixed per-rank batch a
token budget therefore halves steps at world=2 instead of silently training
2× tokens at the wrong schedule point (`TWO-GPU-DDP.md:36`; `lr_at` call
`trainer.py:572-581` unchanged, now over global steps).

SFT masked loss across ranks: REFUSED at world>1 in v1 (cross-rank mass
allreduce needed for `share`, `[m7] step.py:105-133` /
`[wt-v3] step.py:114-156`; `TWO-GPU-DDP.md:32`). Pretrain only.

### B11 — inert router at experts=1 (M)

Under torch DDP this forced `find_unused_parameters=True`
(`TWO-GPU-DDP.md:29`, bench `tools/ddp_bench.py:118`). Under manual sync the
cost vanishes (no graph traversal), but the router still sits in the flat
buffer with `grad=None` every step. DESIGN: freeze it at build when
`moe_experts==1` (`train/freeze.py` machinery, call `trainer.py:217-219`
before optimizer build) — it cannot affect output on the fastpath, and
exclusion from the flat list is then by construction. Zero-filled sync of a
never-grad param is the rejected alternative (AdamW8bit would step it on
zeros, decay included, `optim/eightbit.py:370-371` skip logic defeated).

## 2. Collective pre-flight (fail-fast, no silent fallback)

New startup phase, before model build, in `train/dist.py` (one new file;
topology dispatch home per `MTS-H100-ENGINE.md:45` allowlist). Runs identically
on every rank; every refusal is a `LoudError` naming the probe and the value.
**There is no fallback-to-world=1 code path** — if torchrun env is present and
init/probe fails, the process exits nonzero. Absence of torchrun env = world=1
single-GPU run, same code (§0).

Probe protocol (measurements are DESIGN targets to implement; MTS T1-T10
unknowns `MTS-H100-ENGINE.md:84-95` are the input list):

- **P0 env resolve.** `WORLD_SIZE/RANK/LOCAL_RANK` (torchrun env,
  `tools/ddp_bench.py:82-84` precedent). Refuse if partially present
  (some set, some missing) or non-integer. `device = cuda:{LOCAL_RANK}`.
- **P1 inventory.** `torch.cuda.device_count()`, per-device name/SM/VRAM
  (kit exists: `tools/rent_bench/probe_gpu.py`, `MTS-H100-ENGINE.md:81-83`).
  Refuse if `device_count < world` on this node. Record device classes;
  heterogeneous classes in one world (e.g. 5070 Ti + 5060 Ti) → refuse
  equal-token launch, require the startup config to state per-rank tokens
  (unequal-docs is DEFERRED machinery, `tools/ddp_bench.py:85-86,126-127`
  bench precedent only — v1 refuses rather than half-implements it).
- **P2 peer access.** `torch.cuda.can_device_access_peer(i, j)` all ordered
  pairs + NVLink link presence/status per pair (`nvidia-smi topo -m` /
  `nvlink --status` class facts, MTS T4). Refuse on any `False`.
- **P3 NCCL init.** `init_process_group("nccl", ...)` + barrier. Refuse on
  any exception (backend unavailable, rendezvous failure). No CPU/gloo
  fallback at world>1.
- **P4 measured collectives.** (a) allreduce effective BW: sizes
  1/16/256 MB, 20 iters, median; effective GB/s =
  `2*(N-1)/N * size / time` (MTS T6 protocol, `MTS-H100-ENGINE.md:91`).
  (b) ping-pong: 4 KB latency (µs, median of refills after warmup) and
  256 MB BW (MTS T7, `:92`). Results journalled rank0 + printed every rank.
- **P5 gpulock + arm refusals.** Per-device claim (B5) and the B4/B9/B10/SFT
  refusal bundle checked here, before any allocation beyond the probe.
- **P6 barrier, handoff.** Model build proceeds; probe JSON is part of the
  `start` record neighbourhood (rank0 journal, B6).

Thresholds (DESIGN; MTS T6/T7 anchors): allreduce ≥100 GB/s → sync negligible;
25-100 GB/s → pass with journal warning; **<25 GB/s → refuse world>1**
(arithmetic: 191M bf16 grads ≈0.38 GB/step is >15 ms at 25 GB/s unoverlapped
in v1, and the refusal must trigger before a silently sync-bound multi-day
run — 10 GB/s MTS "no sharding" line, `MTS-H100-ENGINE.md:91`, tightened
because v1 has no overlap). Latency <20 µs pass / ≥100 µs refuse (MTS T7).
Local PCIe P2P bandwidth is **UNKNOWN** today (`MTS-H100-ENGINE.md:92` citing
`DEEPSEEK-STACK.md:193-194`) — the probe, not this doc, decides whether the
local 2-card launch passes P4. H100 NVLink presence is likewise UNKNOWN until
Gate 0 T4/T6 (`MTS-H100-ENGINE.md:89-91`).

## 3. Stochastic rounding × deferred scale stash: ordering proof

Question posed: sync-then-`scale_grads`, or `scale_grads`-then-sync?

**Answer: `scale_grads` locally first, then sync includes scale grads.
Sync-then-scale is equivalent for one branch and wrong for the other.**

Facts (anchors):

- Non-stash branch: `scale.grad = (shadow.grad * code).sum(...)`
  (`[m7] model/quant.py:429`; `[wt-v3] model/quant.py:377`). `shadow.grad`
  already sums every use's grad (`[m7] model/quant.py:405-407` linearity
  note). Code is a function of the shadow only (`ternary_codes`,
  `[m7] model/quant.py:176-189`) — identical across ranks given identical
  params at step start (maintained invariant: previous step's sync + fused
  SR below).
- Stash branch: fp4 dw backward accumulates a dense-identity value
  `sum(g*(x@code^T))` per use into `_dscale_stash` fp32
  (`[wt-v3] model/quant.py:326-338`); `scale_grads` pops it into `scale.grad`
  (`[wt-v3] model/quant.py:365-367`). Consume-once: entry deleted on
  consumption, never re-read (`:327-331,:344-349`).

Proof sketch. Let `g_r` be rank r's accumulated shadow grad, `c` the shared
code, `x_{r,u}` rank-local activations.

- Non-stash: `mean_r[(g_r*c).sum] = (mean_r g_r)*c).sum` — multiplication by
  a rank-invariant constant and summation commute with the mean. Both orders
  equal. ∎
- Stash: correct global value is `mean_r[ Σ_u g_{r,u}·(x_{r,u}@c^T) ]`
  summed to scale shape. Sync-then-scale would compute
  `(mean_r Σ_u g_{r,u}) · c` summed — the quantised-`dt` form whose
  cancellation error the stash exists to remove (dw scale-grad rel err
  median 0.278→0.0044 measured, `ENGINE-V3-BLUEPRINT.md:358`). These differ
  whenever activations differ across ranks, i.e. always. **Only
  stash-then-sync is correct.** ∎

Hazard flagged (stash consume-once × rank-varying `grad is None`): a slot
with `shadow.grad=None` on one rank keeps its stash accumulating
(`[wt-v3] model/quant.py:354-355`) while another rank pops it — stash spans
diverge permanently. Unreachable in v1's refused-arm envelope (B9 refuses
`experts>1`; dense ternary slots receive grad every step; frozen slots have
`None` on *all* ranks symmetrically). Recorded as the reason B9's
`experts>1` refusal is load-bearing for B2, not just B9.

Stochastic rounding interaction. SR happens inside `optimizer.step()`, after
all syncs — ordering vs grad sync is therefore already safe. The drift risk
is RNG *identity*: per-parameter arm draws `torch.randint_like`
(`optim/eightbit.py:84`, used `:396`) and batched arm draws
`torch.randint` (`:477`) from the global CUDA RNG — any consumption difference
between ranks becomes permanent param drift (`TWO-GPU-DDP.md:28`).
`[wt-v3]` fused arm is already per-step seeded:
`seed ^ (k * 0x9E3779B1)` (`[wt-v3] optim/eightbit.py:569`) with `salt` =
parameter enumeration index (`:586,:601`) — identical across ranks by
construction when `k` is uniform, which B3 guarantees (all ranks step or
scrub-zero together; `[wt-v3]` always steps, `step.py:198`).

DESIGN: at world>1 require the fused AdamW8Bit arm; refuse per-parameter and
batched arms at preflight (named refusal). No new seeding code. Consequence
for resume: `_draws_randomly` (`train/resume.py:162-166`) drops its
`adamw8bit + bf16` clause for the fused arm only — rounding state is `(k,
salt)`, i.e. pure functions of step count, so a resumed run reproduces draws
without any RNG blob. `loop_depth_sampling` still draws process RNG
(`trainer.py:549-553`) → refused at world>1 (B9), so B7's rank0 `rng_state`
is sufficient in v1.

Equivalence claim, precise: under (i) identical params at step start,
(ii) `scale_grads`-then-sync, (iii) B3 uniform finite decision, (iv) fused
SR: one world-N step equals the single-rank step on the global (draw-slice,
B10) batch **up to floating-point reduction order** in the two collectives.
Bitwise equality across world sizes is NOT claimed (NCCL tree order vs
sequential accumulation; cf. `TWO-GPU-DDP.md:113-117`).

## 4. Expert-parallel / staged-sparse sketch for ≤3B MoE — DEFERRED

Design level only. No implementation tasks in §6 except the Gate-0 probe that
decides whether this section ever activates.

Shape in scope: MOE3B, 2,876,467,413 total / 116,060,565 active params
(`CHEAP3B.md:44` via `MTS-H100-ENGINE.md:127`). Monolithic need 23.05 GiB
current-stack / 9.66 GiB economy-EST (`MTS-H100-ENGINE.md:127`) — at MTS this
fits one 40 GB H100 tier, so **DDP replica (B1-B11) is the ≤3B pick when it
fits one device**; EP is for the case it does not (local 16 GB cards at
current-stack need, or a future tier surprise).

Sketch, if Gate 0 (T4 NVLink + T6 ≥100 GB/s, `MTS-H100-ENGINE.md:89-91`)
proves the fabric:

- **Shard ownership.** Expert-parallel group = the world. Expert e owned by
  rank `e mod EP`. Router, shared expert, embedding, head, norms replicated
  on every rank (synced by §0 flat allreduce). Owned experts' ternary scales
  are shard-local parameters (synced only with their expert, i.e. not at all
  across ranks — their grads come solely from dispatched tokens).
- **All-to-all placement.** Inside `MoE.forward` (`model/moe.py:111-145`):
  after router topk/weights (`:115-118`), one dispatch all-to-all groups
  tokens by owning rank; expert compute (`:128-138` eager loop or
  `_forward_capacity` `:155+`) runs locally on owned experts; one combine
  all-to-all returns outputs. Capacity dispatch's fixed slots
  (`moe.py:147-153`) make per-expert shapes static but per-rank token counts
  remain device values — EP is graph-incompatible by construction, eager
  only, consistent with B4.
- **Router balance across ranks.** `pending_hits` allreduced SUM (global
  counts) *before* `update_balance` (`moe.py:92-109`); bias update from
  global load is then rank-identical. `expert_hits` journalled as global
  sums. Router grads sync via §0 (replicated param). Entropy/dropped gates
  per blueprint §6 (`ENGINE-V3-BLUEPRINT.md:502`).
- **Staged alternative (no fabric).** Independent per-shard runs, Stage A/C
  serial — the current MTS pick when no interconnect exists
  (`MTS-H100-ENGINE.md:127`, `CHEAP3B.md:218-265`). Zero collectives; each
  shard is a world=1 run of the existing trainer. This is the fallback and
  needs no EP code.

**DEFERRED implementation.** DeepEP-class machinery is rejected at this
scale/topology (Hopper+ NVLink+RDMA requirements,
`MTS-H100-ENGINE.md:112-117`). EP activates only on a Gate-0 NVLink verdict
plus the isoFLOP pilot (`MTS-H100-ENGINE.md:127`).

## 5. Verification gates (measurable)

All gates run with §0.1/§0.2 architecture+reliability green in the same run —
a speed number from a run with any red reliability gate does not count
(`MTS-H100-ENGINE.md:401-405`).

| Gate | Protocol (exact) | Pass |
|------|------------------|------|
| G-DATA | B10 draw-slice: concat per-rank windows ≡ single-process `batch*world` draw, bitwise, for 100 windows | exact equality |
| G-PARITY-10 | Token-matched tiny run, world=1 10 steps vs world=2 5 steps (equal global tokens), draw-slice windows, train138m-shape ternary+adamw8bit-fused+param_clip+EMA config | relative loss diff ≤1e-6 over the 10-step window (MTS resume tolerance form, `MTS-H100-ENGINE.md:52`); requires fused SR (§3) |
| G-PARITY-200 | Same arms extended: world=1 400 steps vs world=2 200 steps eager, same heldout `eval_batches`/seed both arms | \|Δeval_loss\| ≤ **0.02** absolute (blueprint paired-trajectory bound, `ENGINE-V3-BLUEPRINT.md:180-183`); train last-10 mean within 0.02. Step-matched statistical form (bench tol 0.05, `TWO-GPU-DDP.md:78-81`) explicitly NOT used — token-matched draw-slice makes the tighter bound well-posed |
| G-REPLICA | End of G-PARITY-200: Σ‖p‖² checksum spread across ranks (bench form `tools/ddp_bench.py:203-212`) | `replica_reldiff` ≤1e-4 (DESIGN-proposed bound, labelled unmeasured; tighten from first measured run, never loosen silently). Bitwise 0.0 is a FAIL-by-construction expectation, not the gate (`TWO-GPU-DDP.md:113-117`) |
| G-SCALE-UNIT | Per-rank distinct synthetic scale grads + one stashed slot per rank | synced scale grads equal analytic mean for both branches (§3); stash consumed exactly once per rank, identical consumption step |
| G-FINITE | Poison rank 1's batch with NaN loss at step k | both ranks scrub-zero step k identically; AdamW8bit `k` stays in lockstep; journal `nan_guard` delta identical; no hang |
| G-COUNTER | Mechanism counter zero on one rank only (test-only counter) | run-wide `MissingReport` naming it on all ranks; no collective hang |
| G-RESUME | 2-rank 5-step run → kill → resume from rank0 ckpt, all ranks load | shard/state hash equality at restore; ≤1e-6 rel loss divergence first 10 steps; ≤0.02 abs over 200 steps vs uninterrupted same-seed run (MTS §0.2 form, `MTS-H100-ENGINE.md:52,:277-279`) |
| G-KILL | SIGKILL one rank mid-run at MTS/local 2-rank | heartbeat timeout fires (3× ckpt interval, `MTS-H100-ENGINE.md:287-295`); survivors abort `LoudError`, **never** step on N−1 ranks (that outcome is FAIL by definition, `:54,:299-305`); resume from last committed ckpt passes G-RESUME |
| G-SCALE-EFF | MTS only: agg tok/s at N=4 / 1×H100 same-engine same-mode tok/s | **≥70% at N=4** (`MTS-H100-ENGINE.md:63,:153-156`) AND N=4 aggregate > 1.44× the 1× graph baseline (`:164-168`), else report "lanes win", ship world=1. Local 2× consumer cards have no N=4 arm — correctness gates only |

Status honesty carried from the audit: the bench behind `TWO-GPU-DDP.md` was
NOT MEASURED (no idle window, `:103-117,:187-194`). G-PARITY/G-SCALE-EFF
numbers above are gates to pass, not results. First implementation task (§6,
T1) ends with the local 2-rank bench run that replaces every DESIGN-proposed
threshold with a measured one or refuses the launch.

## 6. Implementation task breakdown

Order is dependency order. LOC = src delta estimate (tests separate).
All tasks are OpenSpec changes with 2-verifier gate per blueprint §5.2;
sketched names only.

| # | Task | Files | ≈LOC | Depends | Main risk |
|---|------|-------|-----:|---------|-----------|
| T1 | `train/dist.py`: env resolve, P0-P6 probe, flat grad buffer + allreduce-mean, MIN flag sync, replica checksum; journal probe JSON | new `train/dist.py`; `core/caps.py` binding (allowlist, `MTS-H100-ENGINE.md:45`) | +220 | — | P4 thresholds refuse the local launch (UNKNOWN PCIe BW) — then local DDP waits for a fabric decision, H100 path unaffected |
| T2 | Step integration: B2/B3 order (scale_grads → pre-scrub flags → local scrub → sync → cap → MIN mask → clip → step) in eager step; frozen-router-at-E=1 (B11) | `train/step.py` (`[wt-v3]` baseline), `train/freeze.py` call site `trainer.py:217-219` | +70 | T1 | Stash `grad=None` asymmetry (§3 flag) — fenced by B9 refusals |
| T3 | Refusal bundle: B4 graph sites (3), B9 arms, SFT, heterogeneous, fused-arm-only (§3) | `train/graph.py::_refuse`, `train/trainer.py:294-310` block, `train/resume.py:162-166` (`_draws_randomly` fused clause) | +50 | T1 | Refusal placed where world unknown — all sites take explicit `distributed` flag from T1, never env reads scattered in hot files (sync-gate R8, `ENGINE-V3-BLUEPRINT.md:316-320`) |
| T4 | Per-device gpulock (B5) + ALLOW_SHARED refusal at world>1 | `train/gpulock.py:30,:114-152`, call site `trainer.py:118-133` | +45 | T1 | UUID read portability (ctypes fallback marked `ponytail:`) |
| T5 | Journal/checkpoint/counters (B6/B7/B8): rank0 journal shim, boundary loss reduce, synced `counters.check()`, rank0-only saves | `train/trainer.py` (sites §1.B6/B7/B8), `train/resume.py` keys | +90 | T2,T3 | Silent rank>0 divergence if a write site bypasses shim — gate: grep audit of `journal.write` sites in startup checklist |
| T6 | Data draw-slice + global token budget (B10) | `data/bin.py:43-107`, `trainer.py:153-163,:595-612` | +45 | T1 | Prefetch slice mismatch (same RNG function, test G-DATA) |
| T7 | Gates: G-DATA, G-SCALE-UNIT, G-FINITE, G-COUNTER, G-PARITY-10/200, G-REPLICA, G-RESUME, G-KILL (local 2-rank) | `tests/` (new `test_dist*.py`), `tools/ddp_bench.py` retired → folded into gate script | tests only ~250 | T2-T6 | G-PARITY-200 flakiness from reduction-order noise — tol is pre-registered (§5), do not tune post-hoc |
| T8 | First measured local run + threshold ratification; MTS Gate-0 retry (T4/T6 probes, `MTS-H100-ENGINE.md:97-103`) | evidence docs only | 0 | T7 | No idle GPU window (audit precedent `TWO-GPU-DDP.md:187-194`) — deliver NOT MEASURED, never fabricate |
| T9 | **DEFERRED** split-body graph (capture ends at `scale_grads`, collectives outside replay) | `train/graph.py` new body split, `trainer.py:460-477` | +150 est. | T7 + G-SCALE-EFF fail evidence | Capture-trace gate: zero collectives in trace; replay determinism re-proof |
| T10 | **DEFERRED** expert-parallel (§4) / sharded checkpoint (MTS §5.1) / elastic membership | — | — | Gate-0 NVLink verdict | Explicitly out until fabric proven |

Total v1 (T1-T6): ≈520 src LOC + ~250 test LOC.

First implementation task: **T1** (`train/dist.py` probe + collectives),
because every later task consumes its topology object and its refusals have
not yet been measured against any real fabric.

### Explicit NOT-DONE list

- Split-body CUDA graph with outside-capture collectives (T9) — phased after
  eager correctness + measured scaling.
- Torch `DistributedDataParallel` wrapper path (B1 fallback only).
- FSDP / tensor / pipeline parallelism (rejected `MTS-H100-ENGINE.md:117-120`).
- Expert-parallel implementation (§4 sketch only).
- Sharded checkpoint files + manifest (MTS §5.1); v1 is rank0 single-file.
- Elastic membership / continue-on-N−1 (abort-all + restart only,
  `MTS-H100-ENGINE.md:299-305`).
- SFT at world>1; routed-MoE (`experts>1`) at world>1; keystore/slots/tape/
  `loop_depth_sampling` at world>1 (B9/B10 refusals).
- Heterogeneous-card unequal-token runtime (refused at P1 in v1).
- Multi-node / mpirun launch (single-node torchrun contract only).
- Eval-on-rank0-only optimisation (all-rank eval in v1, B6).
- Sync/backward overlap bucketing (v1 sync is post-backward, §0).
- Any silent fallback from world>1 to world=1 (§2).

Skipped by design, add when measured: NCCL tuning knobs beyond the P4 probe,
per-step loss allreduce (boundary-only in v1), `find_unused_parameters`
anything (mechanism does not exist under §0).

## 7. Re-debug B (scope/regressions): T2 diff, wt-v3 uncommitted, HEAD 3c5a973

Canonical doc is this main-tree copy; wt-v3 has no `research/` copy. Reviewed
2026-12-13, read-only on the code, verdict **PASS B-ddp-t2** (no T2 regression).
- Scope: diff touches exactly `train/step.py`, `train/graph.py`,
  `train/trainer.py`, `train/gpulock.py` plus new `tests/test_dist_t2.py`; no
  `dist.py`/`model`/`config` change. `train/checkpoint.py` went dirty mid-review
  (23 mypy errors, `test_sharded_checkpoint.py` untracked) from a parallel
  agent; not part of T2.
- Diffstat: step +31/-0, graph +10/-2, trainer +118/-38, gpulock +41/-11,
  test_dist_t2.py new 343 lines. The claimed +12/+156/+52 are the
  insertions+deletions totals of graph/trainer/gpulock, -51 is total deletions,
  and -19 matches no file (stale).
- Flags/env: none added. `DORMOUSE_CKPT_COPY` is pre-existing
  (`HEAD:trainer.py:982`) and only moved under the rank0 save; added
  `dist.enabled` reads are the existing single dist path, and
  `GradSync(enabled=True)` is constructed only at world>1.
- mypy: the 4 T2 src files are clean. `mypy src` now shows cli.py:173
  (pre-existing) plus the parallel checkpoint.py errors; with T2 alone,
  cli.py:173 is the only remaining baseline error. The trainer.py:210
  `type: ignore[assignment]` is removed and the assignment type-checks.
- ruff: `check` and `format --check` clean on all 5 files.
- Sync census (harness regex, COMPARE-HARNESS.md:71-73) on trainer.py:
  old f9c22f5 = 3, wt-v3 HEAD = 6, working tree = 6. T2 adds 0
  sync/host-read lines. The SWAP `sync:trainer` row still FAILS (6 > 3);
  this predates T2.
- Journal shim: `Journal` is a dataclass, so `_RankJournal(path=...)` opens
  nothing; only `Journal.open` mkdir/loads. Rank>0 overrides
  write/begin/flush/close, every site goes through `_journal_call`, `.path` is
  never read, and resume gets a never-existing `.rankN.jsonl` with only rank0
  adopting the reopened journal. No file open on rank>0.
- gpulock: `device_key=None` keeps the base `CLAIM`; trainer passes a key only
  at world>1; tests/tools call `claim(path)` unchanged; preflight reads base
  `CLAIM` and tolerates absence (OSError -> None). World=1 unchanged.
- Residual: rank0-only saves have no barrier (rank>0 waits at the next
  collective, no process-group destroy in trainer.py), and `counters.check()`
  is not rank-synced yet (B8, later task).


## Appendix: T2 re-debug A (semantics/correctness), 2026-12-13

Read-only verification of the T2 uncommitted diff in `wt-v3`: no edits there, no
process group, CPU threads 2, fake collectives. The worktree was being edited
while this ran, so every result is pinned to a frozen snapshot (18:04) by sha256
prefix: `dist.py 67c8c5f72240`, `step.py 0f259ffb9da4`,
`graph.py ca44645f6bb2`, `trainer.py 066b27d449d5`,
`gpulock.py 07b75e2f1421`, `tests/test_dist_t2.py 4cd4f9aa1353`; the HEAD
side is git-archive `3c5a973`. Post-snapshot live edits
(`trainer.py 8087a39dbbe4`, `test_dist_t2.py 287efeffdb3b`, a new
`checkpoint.py` diff) were not re-verified; `dist.py` itself was already
modified vs HEAD before the snapshot, though it is absent from the original
diff stat.

**Verdict: PASS** on all six checks, from independent probes rather than the
submitted tests.

1. World=1 bit-identity, HEAD `3c5a973` vs snapshot: a seeded fixed-batch probe
   (two optimizer steps, finite arm plus NaN arm) compared loss, grad_norm,
   bad_steps, every grad and every parameter. 172 tensors, 0 mismatches under
   `torch.equal` (the NaN loss field is all-NaN on both sides).
2. `step.py` order, static and recorded at runtime: presence SUM, flat SUM,
   `param_clip`, MIN, i.e. `["SUM","SUM","CAP","MIN"]`. `local_ok` is captured
   pre-scrub and pre-cap: a NaN loss yields MIN flag 0 while the wire flat is
   finite, so the scrub provably ran before the mean. `sync_checks` with an
   enabled sync refuses before any collective (zero allreduce calls).
3. Presence asymmetry refuses in both directions (peer has an extra grad; peer
   lacks one); a symmetric set that includes an all-rank-absent grad passes. A
   peer-bad MIN verdict zeroes every grad, and a local NaN loss is MIN-reduced
   through the step even when the peer is ok.
4. Mocked world=2/rank=1 on the real `Trainer` loop: 0 `save` calls, canonical
   `run.jsonl` and `ckpt.pt` byte-identical to the rank0 run, dummy
   `.rank1.jsonl` never created, six journal kinds exercised through the no-op
   shim, and the rank1 model moved 21 tensors in memory (the run is not
   vacuous).
5. gpulock: keyed path `holder.<key>`; the same key twice is silent; a second
   different key raises `LoudError` and creates no file; a second *process* on
   the same card is refused by flock and cannot take the file over; no key
   keeps the base file and touches no suffixed file.
6. `tests/test_dist_t2.py` on the snapshot: 13 passed (exact). Adjacent
   `tests/test_dist_t1.py`: 28 passed. The post-snapshot live
   `test_dist_t2.py`: 15 passed.

Findings (snapshot line numbers):

- **M** `src/dormouse_train/train/dist.py:71,332-367`: the flat buffer is bf16.
  It is documented as a compression trade, but `G-PARITY-10` (§5) is registered
  at 1e-6 relative loss diff, while one bf16 rounding of grads per step is about
  2^-9 relative. It is not expected to meet 1e-6 without a measured bf16 floor
  (or an fp32 gate arm); re-register the bound, do not silently loosen it.
- **L** `dist.py:350`: `torch.equal(summed, present * world)` forces a host
  synchronisation every step in the hot path, which B3's no-host-read rule
  excludes. Fold presence into the MIN flag, as the comment's planned upgrade
  says.
- **L** `trainer.py:92-94`: `_RankJournal.write` returns `{}` without the
  parent's `KINDS` validation, so a misspelled journal kind is silent on rank>0
  and loud on rank0.
- **L** `trainer.py:299`: the comment says "flat fp32 buffer"; `GradSync`
  allocates bf16. (`probe_topology` at `:158` running before the claim at
  `:162` matches P5's "before any allocation beyond the probe", not a finding.)

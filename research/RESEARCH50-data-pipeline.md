# RESEARCH50 — zero-copy pinned data pipeline (host-gap elimination)

2026-12-13. Design only; no src edits. Basis: `ENGINE-PRO.md` §1 S4, §2 `data/`,
R4, §5 Phase 2; `V3-M2-OPTIMIZER.md` (slice-copy + memo edit pass on
`wt/v3-m2-data@9527568`); current tree `train/src/dormouse_train/data/bin.py`,
`train/graph.py`, `train/trainer.py` read this pass. All times labelled
MEASURED/ESTIMATE. Production basis unless stated: 8,192 tok/step, step
323.3 ms median, 25,340 tok/s (MEASURED, ENGINE-PRO §4 / SPEED-100K).

## 0. Where the copies are today (verified in-tree)

| stage | site | copies / cost |
|---|---|---|
| window RNG | `data/bin.py:103-104` (redrawn: prefetch `_starts` `:46-47` + batch) | 65-71 us/draw MEASURED (M2) |
| assembly | `bin.py:105-107` `np.stack` per-row slices + `.astype(np.int64)` | 2 temporaries (uint16 stack, int64 widen) + per-row Python |
| accum stack | `trainer.py:624-625` `torch.stack(xs/ys)` when `accum>1` | 1 extra full copy |
| pageable->pinned | `graph.py:482-483` `host_x.copy_(x)` (blocking host copy) | 128 KB @ 8,192 tok int64 x+y |
| pinned->device | inside captured graph `graph.py:302-303`, static `host_x/host_y` `:285-286` | DMA, recordable only from pinned (`graph.py:44-46`) |
| page arrival | `bin.py:49-82` thread-per-step, `POSIX_FADV_WILLNEED` for step k+1 only | cold read 47 ms vs warm 0.2 ms MEASURED (`bin.py:29-31`) |

Two corrections to inherited numbers: (a) 47 ms is **14.5% of the 323.3 ms
step**, not 6.5% — the 6.5% in `bin.py:30` predates the 323 ms clean step;
(b) the M2 slice-copy+memo pass (`V3-M2-OPTIMIZER.md:100-133`) is **not in
this tree** — `bin.py:105` still `np.stack`s. Phase 0 below merges it first;
nothing here is designed against the stack path surviving.

M2 slice-copy MEASURED (warm pages, CPU≤2 threads, noisy cross-run):
32x1024: 0.284 ms vs gather 0.359 / stack 0.372; 64x4096: 0.571 ms vs
gather 1.119 (1.55x slower than stack 0.722). Bitwise-equal outputs and
1-entry `window_starts` memo (key `(seed,step,batch,seq)`) verified there.
These are host-assembly times only, not step times.

## 1. Design (one path, ENGINE-PRO R4/R8)

```
mmap uint16 (pagecache) ──producer thread──> pinned ring slots ──main step──> graph host_x/y ──DMA in replay──> device x/y
   read-only, OS-evicted        slice-copy          int64, D slots           memcpy 128 KB         captured copy
```

- **Primaries (storage read): mmap pagecache, kept.** `np.memmap(mode="r")`
  (`bin.py:27`) is the only read path: zero application copies, OS readahead
  + eviction own the cache, file never loaded whole. Ranked alternatives,
  rejected with reasons: `pread` into pinned slot (equal copy count, adds fd
  management, loses pagecache fault-ahead — keep only if §4 gate shows
  mmap fault cost dominates); `cudaHostRegister` over the mapping (pins
  pagecache pages hostage against eviction, VMA-lifetime bugs, no copy
  saved vs slice-copy into pinned); `/dev/shm` staging (extra copy, no win).
- **Producer: one persistent worker thread** (M2 queue #3; replaces
  thread-per-step + B `posix_fadvise` syscalls/step). It owns the mmap, the
  memoised starts, and all page faults. Worker loop: wait for demand for
  step k, slice-copy rows directly into ring slot (uint16->int64 widening
  in the same pass via numpy assignment into the preallocated pinned
  buffer, x from `buf[s:s+seq]`, y from `buf[s+1:s+seq+1]` — two slice
  assignments/row, no stack temporary, no `astype` temporary, no int64
  index temporary: removes the 2.1 MB transient M2 measured), then
  `posix_fadvise(WILLNEED)` for step k+D windows (page-rounded spans as
  `bin.py:65-75` today), publish slot with a `threading.Event`/condition.
  Overlap token s+1..s+seq is read twice from warm pagecache/L3 instead of
  materialising a `[B,seq+1]` temporary — measured-cheaper-or-equal by M2's
  slice numbers; only revisit if §4 says otherwise.
- **Ring: D pinned slots, one item = one trainer step** (all `accum`
  micros slice-copied contiguously into `[accum*B, seq]` x/y slots).
  Slot shape must equal the graph's static `host_x` shape at build;
  mismatch is a build-time refusal, never a runtime reshape. SFT/masked
  and ReplayMix stay synchronous outside this pipeline (graph already
  refuses SFT, `graph.py:11`); pretrain uint16 only in v1.
- **H2D overlap, graph path (v1, the only path):** captured copy stays.
  Main thread does `host_x.copy_(slot_x)` (pinned->pinned memcpy,
  ~7 us ESTIMATE at 128 KB / 20 GB/s) then `graph.replay()`. The producer
  refills the freed slot during step k. This keeps R8 single-path: no
  per-slot graphs, no copy-out-of-graph variant. Overlap is already
  total for the DMA itself (inside replay, GPU-ordered).
- **H2D overlap, eager/reference path:** `slot.to(device, non_blocking=True)`
  issued by the trainer while step k-1 computes is *not* available on one
  stream; v1 eager stays same-stream `non_blocking` from pinned (still
  async vs host, DMA ~5 us at 128 KB / 25 GB/s PCIe ESTIMATE). A dedicated
  copy-stream + event handoff is specified only as the §5 escalation if
  the gate fails on the eager arm — it is not built speculatively.
- **No fallback path.** Pinned allocation failure, producer exception, or
  ring underflow at a step boundary is a loud refusal surfaced at that
  boundary (`LoudError`), never a silent switch to `np.stack` assembly.
  Rollback is `git revert` of the change commit (ENGINE-PRO §8.4).

Interface (data/, 650 LOC budget ENGINE-PRO §8.3):

```python
class TokenPipeline:            # one public class, data/pipeline.py
    def __init__(self, bin: TokenBin, batch, seq, accum, seed, depth) -> None
    def start(self, step: int) -> None        # producer issues first D fills + advises
    def take(self, step: int) -> tuple[Tensor, Tensor]   # pinned x,y for this step; blocks only on underflow
    def stop(self) -> None                    # drain-safe at eval/checkpoint boundaries
```

`TokenBin.batch()` survives only as the correctness oracle in `verify/`
(it is the `(seed,step)` identity definition, `bin.py:84-107`).

## 2. Queue-depth arithmetic

Little's-law form. Producer service time per batch `S`, step time `T`,
worst observed fill latency `L` (pagein burst). Depth must satisfy both
throughput (`S < T`, else no depth saves you) and latency cover:

```
D = clamp( ceil(L / T) + 1 , 2 , Dmax )      Dmax = floor(pin_budget / slot_bytes)
```

| case | S or L | T | rho=S/T | D |
|---|---|---|---|---|
| warm production (M2 0.571 ms @64x4096; 0.284 @32x1024) | 0.6 ms | 323.3 ms | 0.002 | 2 |
| cold pagein, every step (MEASURED 47 ms) | 47 ms | 323.3 ms | 0.145 | 2 |
| 10x cold burst (465 ms ESTIMATE) | 470 ms | 323.3 ms | 1.45 | 3 |
| fast step T=50 ms, cold | 47 ms | 50 ms | 0.94 | 2 (throughput-marginal: warn) |
| smoke step T=10 ms, cold | 47 ms | 10 ms | 4.7 | 6 |
| T=2 ms micro-shape, cold | 47 ms | 2 ms | 23.5 | 25 -> clamped; gate expected to refuse (see below) |

Decision: **D=2 at production shape, D computed by the formula at build
from measured `T` (first-20-step median, boundary) and the 47 ms cold
constant, clamped to pinned budget** (default cap 64 MB pinned:
128 KB/slot production -> Dmax 512, non-binding; 4 MB/slot @64x4096 ->
Dmax 16). The `T=2 ms` row is the honest limit: if `S > T` in steady
state the pipeline cannot hide host work and the build refuses with the
rho number named — host-gap≈0 is then false by arithmetic, not by flag.
Advisory depth = D (today: 1, `trainer.py:605-607`); producer advises
step k+D at the moment it fills step k, so pagein latency budget is
`D*T` >= 646 ms at production, vs 47 ms measured cold: 13x headroom.

## 3. Spec sheet

| item | value / rule |
|---|---|
| files | `data/pipeline.py` (new, ~180 LOC ESTIMATE), `data/bin.py` (M2 slice-copy+memo merge, ~120), `train/trainer.py:605-625` batch site replaced by `take()`, `train/graph.py:482` source becomes ring slot |
| budget | data/ ≤650 code LOC (ENGINE-PRO §8.3); pipeline counts inside it |
| slots | D x (x,y) pinned int64, preallocated once at `start()`; never realloc mid-run |
| counters (existing discipline, one mechanism each) | `data_batches_produced` (producer), `data_ring_underflow` (must stay 0; check at eval boundary per R3), `data_pages_advised` |
| invariants | slot for step k written exactly once, read exactly once; overwrite-while-inflight = `LoudError`; batches bitwise == `TokenBin.batch(seed,step)` oracle |
| lifecycle | `stop()` joins producer before eval/checkpoint (eval reads synchronously); thread/fd leak gate: 50 start/stop cycles, fd delta 0 (M2 Debugger-A probe form) |
| refusals | SFT/masked/ReplayMix input, slot-shape != graph shape, pinned alloc failure, `S>=T` at build, file shorter than one window (existing `bin.py:101-102` wording) |
| memory | pinned D*slot_bytes (above); host RAM unchanged (mmap); VRAM unchanged (graph buffers reused) |

## 4. Host-gap ≈ 0 gate — measurement protocol (verify/, never in engine)

Gap definition (the only one that matters): GPU idle time between the
last kernel of step k and the first kernel of step k+1 on the compute
stream, excluding eval/checkpoint/capture steps. Measured externally:

1. **Trace arm:** `torch.profiler` (kineto) chrome trace over one real
   production-config run (`configs/train138m.toml` shape, graph on,
   adamw8bit, EMA on), 50 warmup steps discarded, 500 steady steps.
   Parse kernel spans per step (graph replays appear as the captured
   kernel sequence); gap_k = start(first kernel k+1) − end(last kernel k).
   No engine hooks: profiler only (R9-compliant).
2. **Host arm (same run):** wrapper in the bench harness times
   `take()` wait, pinned->pinned memcpy issue, and `replay()` issue with
   `perf_counter` around the trainer's step call. Cross-check:
   `sum(gap) ≈ sum(host waits)` within trace noise; disagreement >2x
   invalidates the run, not either number.
3. **Cold arm:** fresh token bin never read (or `POSIX_FADV_DONTNEED`
   over steps k..k+D windows from the harness before start), same 500
   steps. This arm exists because warm-only gates pass vacuously.
4. **Identity arm:** sha256 of every produced x/y vs oracle
   `TokenBin.batch` for `(seed,step)`, 20 sampled steps (M2 probe form),
   plus paired 200-step Δloss ≤0.02 vs pre-change tree (ENGINE-PRO §5
   Phase-2 gate form).

**PASS (all must hold, both arms):**

| metric | gate | production equivalent |
|---|---|---|
| gap p50 | ≤0.1 ms | ≤0.03% of 323.3 ms |
| gap p99 | ≤ min(1.0 ms, 1% of step p50) | 1.0 ms = 0.31% |
| gap max (excl. boundaries) | ≤2.0 ms | 0.62% |
| `take()` underflow waits >1 ms | 0 of 500 | — |
| critical-path assembly (host arm, `take`+memcpy+replay issue) p99 | <1 ms | ENGINE-PRO Phase-2 gate, verbatim |
| batch identity | bitwise, 20/20 sampled | M2 probe form |

FAIL attribution ladder (fix in this order, re-run gate): underflow ->
raise D by formula §2; cold-arm-only fail -> advisory depth < D or
page-rounded span bug; host-arm memcpy dominant while trace gap small ->
pass stands (memcpy overlapped by D), note it; trace gap large with
host arm small -> launch latency, escalate to §5 v2 only then.

## 5. Escalation v2 (only if §4 fails on the graph arm)

Move the H2D copy out of the captured graph: body starts at forward,
trainer issues `device_x.copy_(slot, non_blocking=True)` on a copy
stream, records an event, compute stream waits it, then replays. Cost:
one graph recapture + stream/event plumbing; benefit claimed only if
the pinned->pinned memcpy (est. ~7 us) is somehow the gap — it cannot
be at production shape, hence v2 is a named dead-end unless measured
otherwise. Per-slot graphs (D captures, one per ring slot pointer) are
rejected outright: capture cost and pool fragmentation for zero
measured need.

Expected gain, honestly: warm production host gap today is unmeasured
(ENGINE-PRO §1/§4: batch build + journal + Python between replays).
This pipeline removes assembly + pageable copy + thread spawn from
that gap and hides pagein (47 ms cold = 14.5% of step) behind D*T.
Claim: **gap -> ≤1 ms p99 by construction of D; tok/s gain = measured
gap sum / step sum, expected 0.5-3% ESTIMATE (ENGINE-PRO §4 scale),
14.5% only on a fully-cold step.** No 100k tok/s claim: the
55%-non-GEMM kernel wall is untouched.

## 6. Migration (ENGINE-PRO Phase 2, pinned-data-pipeline change)

0. Merge M2 slice-copy+memo into `bin.py` (bitwise probe + 44-test M2
   suite green). 1. `verify/bench/host_gap.py` per §4 against today's
   tree — baseline gap number recorded before any pipeline code.
2. `TokenPipeline` + trainer/graph wiring; `sync_gate` clean (no new
   per-step host reads; `take()` wait is host-side, no tensor reads).
3. Gate §4 both arms; 2-debugger package (A: batch identity/parity,
   B: sync-class + fd/thread lifecycle). Rollback: revert one commit.

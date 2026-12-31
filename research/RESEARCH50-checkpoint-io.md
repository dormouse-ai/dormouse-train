# RESEARCH50: checkpoint IO at scale — async save, sharded write bandwidth, NVMe/GDS lessons

Status: RESEARCH SPEC SHEET. Complements `WAVE2-SHARDED-CKPT-DESIGN.md` (format v3,
512 MiB `torch.save` parts, `manifest.json` + `CURRENT` publish, retention-2).
WAVE2 explicitly lists as NOT-DONE: threaded/async part writing, hash-while-write
single-pass save ("read-back hashing accepted, ~2× save IO at 3B scale", §5).
This note quantifies that deferred cost, designs the overlapping save, and specs
the microbench that decides format/hash/GDS. No engine code changed.

## 0. Measured local rates (this host, 2026-12-13; methods stated, caveats binding)

Host: Samsung SSD 970 EVO Plus 500 GB, NVMe, btrfs on `/home` (464 GB, 85% used,
73 GB free), 20 threads Xeon E5-2640 v4, 62 GiB RAM, RTX 5070 Ti 16 GB.
Bench files written under the repo dir on btrfs and deleted after each run.
NOTE: a first pass under `/tmp/opencode` measured tmpfs (RAM), not NVMe —
discarded; all rates below are the btrfs numbers.

| # | Operation | Measured | Method / caveat |
|---|---|---|---|
| M1 | Raw seq write + fsync, 2 GiB, 4 MiB chunks | **3.20 GB/s** (2.98 GiB/s), 0.67 s | single writer, `buffering=0`, fsync before timer stop |
| M2 | Raw seq write + fsync, 8 GiB | **3.55 GB/s** (2.42 s; 1/2/3/4 GiB marks 0.48/0.96/1.50/1.99 s — no slowdown visible) | still inside the drive's TurboWrite/SLC window; post-cache sustained rate NOT measured (needs ≥64 GiB run, §6 B1) |
| M3 | `torch.save` dict 2 GiB (4×512 MiB bf16) + fsync file | **1.36 GB/s** (1.27 GiB/s), 1.58 s | WAVE2 v1 part format, single-threaded ser/de. **2.3× slower than raw device** |
| M4 | `safetensors.torch.save_file` same tensors + fsync | **3.13 GB/s** (2.92 GiB/s), 0.69 s | ≈ raw device rate M1. WAVE2 rejected safetensors for v1 (undeclared dep, shared-tensor refusal, §0/§2.3) — the IO price of that choice is 2.3× |
| M5 | Seq read, 2 GiB | 7.06 GB/s | page-cache hit (44 GiB buff/cache) — **not** a cold-device rate; cold read unmeasured (§6 B2) |
| M6 | Read-back + SHA-256, 2 GiB, 1 thread (Python `hashlib`) | **0.28–0.32 GB/s** | WAVE2 §2.4 step 1 hashes parts by streaming read-back. This is the slowest stage in the whole save |
| M7 | SHA-256 of 512 MiB RAM buffer, N threads | 1 thr 0.32, 4 thr 1.18, 8 thr **1.59**, 16 thr 2.50 GB/s | per-part independent hashes parallelise across parts; sublinear past 8 (old Xeon) |
| M8 | BLAKE2b-256, 1 thread, 512 MiB RAM | 0.69 GB/s | 2.2× SHA-256/thread; multi-thread unmeasured |
| M9 | GPU→host copy 1 GiB bf16 ×4, RTX 5070 Ti | pageable 7.00, pinned sync 7.15 GB/s; pinned async enqueue 0.2 ms per 4 GiB, stream total 6.91 GB/s | `train/.venv` torch 2.15, `dst.copy_(src, non_blocking)` on a side stream. Enqueue is free; completion bandwidth is the PCIe/link rate |
| M10 | 20× (4 MiB write + file fsync + dir fsync) | 0.028 s total (~1.4 ms each) | per-part/per-dir fsync is not a bottleneck at 512 MiB part size |

Headline: on this host the save pipeline is **hash-bound, then serialize-bound,
never device-bound**: SHA-256 1-thread (0.30 GiB/s) ≪ `torch.save` (1.27 GiB/s)
≪ device (2.98 GiB/s) ≈ safetensors (2.92 GiB/s) < D2H (6.52 GiB/s).

## 1. Checkpoint sizes (formulas; GiB = 2^30 B)

Model bf16 2 B/param; AdamW8Bit ≈2 B/param; torch AdamW moments 8 B/param;
optional EMA copy +2 B/param (WAVE2 §0). Two scenarios bracket real configs:

- **econ** = bf16 model + 8bit optimizer, no EMA = 4 B/param
- **full** = bf16 model + fp32 AdamW moments + EMA = 12 B/param

| Model | econ | full | retention-2 econ | retention-2 full |
|---|---|---|---|---|
| 600M | 2.2 GiB | 6.7 GiB | 4.5 GiB | 13.4 GiB |
| 3B | 11.2 GiB | 33.5 GiB | 22.4 GiB | 67.1 GiB |
| 35B monolithic | 130.4 GiB | 391.2 GiB | 260.8 GiB | 782.4 GiB |
| 35B staged, per stage (0.93–1.14B trainable params, `SPARSE-35B.md` Stage B/C) | 3.5–4.2 GiB | 10.4–12.7 GiB | 7–8.5 GiB | 21–25 GiB |

Capacity is binding before bandwidth at the top end: local free space is
73 GB ≈ 68 GiB, so even 3B-full retention-2 (67.1 GiB) barely fits beside the
working tree, and 35B monolithic retention-2 exceeds the whole drive.
Monolithic 35B is NOT-DONE training anyway (`SPARSE-35B.md:13,140-156`);
the staged per-stage checkpoint is the realistic 35B row. Frozen-core bytes
in Stage B could be delta-checkpointed (reference base step, store only the
trainable shard) — DESIGN OPTION, not in WAVE2; it would cut Stage-B saves
by the frozen fraction.

## 2. Save time: WAVE2-as-designed vs optimized sync vs async blocking window

WAVE2-as-designed (§2.4): trainer thread does per-part `torch.save`, fsync,
then **streaming read-back SHA-256** (M6). Serial sum per byte:
1/1.27 + 1/0.30 GiB/s ⇒ effective 0.24 GiB/s. Optimized sync: safetensors
write + hash-while-write from host RAM at 8 threads (1.48 GiB/s) ⇒ write-bound
2.92 GiB/s. Async (§3): trainer blocks only for the D2H snapshot of
GPU-resident bytes (all bytes in both scenarios live on GPU in a GPU trainer;
CPU-trainer variant in §3.4), and only for the part of it not overlapped by
the next step.

| Model / scenario | S (GiB) | WAVE2 sync (save+1-thr sha) | Optimized sync (safetensors+hash-while-write) | Async: D2H snapshot (blocking upper bound, no overlap credit) |
|---|---|---|---|---|
| 600M econ | 2.2 | 9 s | 0.8 s | 0.3 s |
| 600M full | 6.7 | 28 s | 2.3 s | 1.0 s |
| 3B econ | 11.2 | 46 s | 3.8 s | 1.7 s |
| 3B full | 33.5 | 139 s | 11.5 s | 5.1 s |
| 35B mono econ | 130.4 | 540 s | 44.7 s | 20.0 s |
| 35B mono full | 391.2 | 1621 s (27 min) | 134 s | 60.0 s |
| 35B staged/stage full | ~12 | ~50 s | ~4 s | ~1.8 s |

(Full-sync read-back hashing assumes the §2.4 streaming loop runs one thread;
8-thread read-back hashing would cut the sha term to S/1.48 GiB/s and
3B-full WAVE2-sync to ~49 s — still 4× the optimized sync. The §2.4 text does
not specify threading; §6 B3 decides it.)

## 3. Save-time fraction at 600M / 3B / 35B

Fraction = T_save / (interval_steps × T_step). Assumptions (all ASSUMED,
scale linearly if wrong): 262,144 tokens/step; H100-class effective
300 TFLOP/s/GPU (MTS-H100-ENGINE ASSUMED bar, never measured on our stack);
dense FLOPs/token = 6·N; 35B MoE ≈3B active ⇒ same step time as 3B dense.
⇒ T_step: 600M 3.15 s, 3B dense / 35B-MoE-active 15.73 s.

| Model / scenario | T_save WAVE2 sync | @100 steps | @500 steps | @1000 steps | @15-min wall interval |
|---|---|---|---|---|---|
| 600M econ | 9 s | 2.9% | 0.6% | 0.3% | 1.0% |
| 600M full | 28 s | 8.9% | 1.8% | 0.9% | 3.1% |
| 3B econ | 46 s | 2.9% | 0.6% | 0.3% | 5.1% |
| 3B full | 139 s | 8.8% | 1.8% | 0.9% | **15.4%** |
| 35B mono econ | 540 s | 34% | 6.9% | 3.4% | 60% |
| 35B mono full | 1621 s | **103%** (save longer than the interval) | 21% | 10% | 180% — infeasible |

Local-card anchor flips the conclusion: on one 5070 Ti at an ASSUMED
70 TFLOP/s effective, 600M T_step = 13.5 s and 3B dense = 67 s, so the same
saves are 4–20× smaller fractions (3B-full @100 steps: 2.1%). Checkpoint IO
only bites when compute gets fast (H100-class) or intervals shrink.
Rule from the table: **sync WAVE2 save stays ≤2% only at ≥500-step intervals
for ≤3B; at 100-step intervals it costs ~9% (full) at any size, and breaks
35B monolithic outright.** Async (§4) moves the blocking term to the D2H
column (≤1% at 100 steps everywhere ≤3B; 35B-mono-full 60 s = 3.8% @100
steps, 0.4% @1000) before any overlap credit.

## 4. Overlapping save design (snapshot-to-host async, streaming per part)

### 4.1 Pipeline

```
step N boundary (after optimizer step N, before EMA/clip update N+1):
  trainer (compute stream):
    1. capture meta scalars on host (step, rng, config/corpus stamps,
       optimizer int-step scalars)               ~µs, no GPU sync
    2. on copy stream (ordered after step-N events): for each part in
       planner order: pinned_stage[i&1].copy_(tensor, non_blocking=True)
       enqueue only                                  measured 0.2 ms/GiB (M9)
    3. record copy-done event; RESUME training (step N+1 fwd/bwd)
  writer thread (same process v1; process variant §4.4):
    4. wait part-ready event → hash stored bytes (per-entry sha256,
       raw-byte rule WAVE2 §2.3; thread pool across parts)
    5. write part from pinned stage (safetensors or torch.save),
       hash-while-write where format allows, fsync part file
    6. after all parts: write manifest.json in tmp dir, fsync manifest
       + tmp dir, rename tmp→step-<N>, fsync parent, publish CURRENT
       (tmp+fsync+os.replace+dir fsync)  = WAVE2 §2.4 steps 2–3, unchanged
  trainer, at the next optimizer-step boundary:
    7. wait copy-done event (join) BEFORE step N+1 optimizer/EMA/clip
       writes mutate any snapshotted tensor; check writer error flag;
       loud abort on writer failure (no publish, §4.3)
```

Ring size: 2 parts × 512 MiB pinned = 1 GiB host RAM regardless of model
size. This is mandatory, not an optimization: a full host snapshot of
35B-mono-full is 391 GiB against 62 GiB local RAM. Streaming per part is
what makes async possible at 35B at all (staged or not).

### 4.2 Why training may overlap the copy (the one new safety argument)

Param/optimizer/EMA/clip tensors are written at exactly three places:
optimizer step, EMA update, clip update — all after the step-N barrier and
all gated by the join in step 7 above. Between barrier and join the compute
stream only *reads* those tensors (fwd/bwd) while the copy stream reads
them for D2H. Concurrent reads of the same device buffers are safe; no
writer exists in the window. Therefore every snapshotted tensor is the
post-step-N, pre-step-N+1 value set — a single-step-consistent snapshot,
not a torn mix. Meta scalars are host-copied at the barrier itself (step 1),
so meta and tensors describe the same step boundary by construction.
Stall bound: stall = max(0, T_snapshot − T_step_window) where the window is
one full step (fwd+bwd of N+1). At assumed H100 step times (§3) the snapshot
(0.3–5.1 s ≤3B) fits inside one step (3.15–15.7 s) ⇒ predicted stall ≈ 0 at
≤3B; 35B-mono-full snapshot 60 s vs step 15.7 s ⇒ ~44 s stall/step-of-save
unless the window is widened to multiple steps (legal: join just before the
first mutating op; params stay read-only across fwd/bwd of several steps —
but optimizer state of *frozen* params and lr-scheduler scalars must then
also be deferred or snapshotted early; NOT-DONE beyond one step in v1).

Backpressure: if the writer drains slower than snapshots arrive, the
2-deep ring fills and step 2 (enqueue) blocks the trainer — loud and
bounded, never silent tensor mutation. Required steady-state writer rate ≥
S / interval_wall: 3B-full at 1000 steps/H100 = 33.5 GiB / 15729 s =
0.002 GiB/s (trivial); at 100 steps = 0.021 GiB/s (trivial). The ring only
matters burst-wise: writer (2.92 GiB/s optimized) vs D2H feed (6.52 GiB/s)
⇒ a 33.5 GiB snapshot takes 5.1 s to feed, ~11.5 s to drain — drain finishes
inside the same 100-step interval (1573 s) with 100× headroom. Async save
is throughput-trivial at sane intervals; its entire value is removing the
sync stall.

### 4.3 Crash-consistency proof sketch

Invariants (WAVE2 §2.4 windows W1–W6 preserved verbatim; async changes who
writes parts, not the publish protocol):

- **I1 (snapshot consistency):** by §4.2, staged bytes ≡ live tensors at
  step N boundary. Proof obligation discharged by the join-before-mutate
  gate; a missed gate is a torn snapshot and must fail the §3-equivalence
  probe bitwise (the probe is the test of this invariant).
- **I2 (part durability before reference):** `CURRENT` is replaced only
  after every part + `meta.pt` is written and file-fsynced, `manifest.json`
  written and fsynced, tmp dir renamed to `step-<N>` and parent fsynced —
  WAVE2 §2.4 steps 1–3 ordering. Writer thread performs all of it; the
  `os.replace(CURRENT)` is the single atomic commit point.
- **I3 (old-or-new, never partial):** crash before the replace ⇒ orphan
  tmp/renamed dir, `CURRENT` byte-identical to the previous step (W1/W2);
  crash during replace ⇒ atomic old-or-new pointer to two fully fsynced
  dirs (W3); crash after ⇒ new step complete (W4 mirror lag is advisory).
  Async adds exactly one new window: crash while the trainer has resumed
  training but the writer has not published. Process death loses the
  in-flight save; recovery resumes from the previous `CURRENT` step.
  Loss bound = one checkpoint interval — identical to a crash during sync
  save, and *smaller* than WAVE2-sync in expectation because the trainer
  spent the background-write wall time making progress. No state exists
  where `CURRENT` names a step whose parts were never fsynced: writer
  error flag is checked at the join (step 7) and publish is refused on
  error; single-card exception propagates, tmp dir removed (WAVE2 §4).
- **I4 (integrity before use):** loader verifies per-part `artifact_sha256`
  before copying that part's entries (WAVE2 §2.5 L3). Hash-while-write
  computes the sha from the staged host bytes actually written — the value
  written into the manifest is thus bound to the bytes on disk by the
  write itself, removing the §2.4 read-back pass *and* its 2× IO. The
  residual risk hash-while-write cannot see (device-side corruption after
  write) is exactly what the loader's part-sha gate still catches.

Power-loss (W6/D8) remains argued-from-fsync-ordering only, as in WAVE2.

### 4.4 Variants and rejected options

- **Writer process instead of thread:** isolates writer crashes and dodges
  the GIL (hashing releases the GIL on large buffers; `torch.save` partly
  does), but pinned staging must move to `shared_memory`/IPC and D2H must
  target it from the trainer process. v1 = thread (fewest files); process
  is the upgrade path if §6 B5 shows >2% compute slowdown. Ponytail note:
  a writer *thread failure is process-fatal anyway* under I3's loud-abort
  rule, so process isolation buys CPU scheduling, not safety.
- **Fork/CoW snapshot (`os.fork` at barrier, child writes ckpt):** classic
  Redis-style; child inherits host tensors copy-on-write while parent
  mutates. Works only for CPU-resident tensors; CUDA context does not
  survive fork usefully for device tensors. Rejected for GPU trainer;
  viable fallback for a CPU trainer (§4.5).
- **Full-snapshot-then-write (Megatron-style `state_dict` to CPU pinned
  copy of everything, then async store):** simplest and proven in
  production frameworks, but needs host RAM = S. Fine ≤3B-full on this host
  (33.5 < 62 GiB), impossible at 35B. The streaming ring (§4.1) is the same
  idea with bounded RAM; prefer it from the start to avoid a rewrite.
- **PyTorch DCP `async_save`:** exists in torch 2.15 but WAVE2 §0 already
  rejected DCP for v1 (floor-version risk, pickled `.metadata` breaks
  `weights_only`). Its async mode also snapshots via CPU copies under the
  hood — same D2H cost as §4.1, less control over the barrier join.
  Revisit only if the format decision reopens.

### 4.5 CPU-trainer variant

If tensors are CPU-resident (today's v3 CPU tests), the snapshot is a
memcpy/clone into the ring. RAM memcpy bandwidth unmeasured here (§6 B6);
clone-then-write adds one full pass over RAM but zero device traffic.
Fork+CoW (§4.4) avoids even that at the price of page-table copies and a
second RSS spike bounded by dirty pages during the write. Either way the
publish protocol and I1–I4 are unchanged; only the snapshot mechanism and
its cost enter the table.

## 5. Sharded/multi-writer and GDS lessons

- **Single-writer is the 35B-mono bottleneck, by design in WAVE2 v1**
  (rank0 writes all parts, §2.3; DDP replica ⇒ rank0 canonical). With
  optimized sync rates the writer needs 134 s for 35B-full — 0.9% of a
  1000-step interval at H100 step times, fine; the WAVE2-sync 1621 s is the
  problem, and it is serialization+hash, not writer count. Multi-writer
  sharding (each rank writes its FSDP shard, DeepSpeed-ZeRO-style) divides
  *device* bandwidth by world size but cannot fix a 0.24 GiB/s effective
  single-stream pipeline until format+hash are fixed. Order of operations:
  hash-while-write → safetensors-or-equivalent → async → multi-writer.
- **Aggregate ceiling:** N writers help only while Σ writer rates < drive
  rate. One 970 EVO Plus sustains ~3 GB/s (M2; post-TurboWrite TBD): a
  second writer to the *same* drive buys nothing; writers must target
  distinct drives. Locally the second "drive" is a 2 TB SATA HDD
  (`ST2000DM008`, ~150–200 MB/s class) — useful only as retention-2
  overflow, not as a parallel writer target.
- **D2H aggregate is shared:** 4 ranks snapshotting concurrently share one
  host PCIe/fabric path (measured 7 GB/s single-GPU here). Aggregate
  snapshot time ≥ S_total/7 GB/s regardless of writer count; at 35B-full
  that's 60 s minimum on this host's link class.
- **GDS (GPUDirect Storage / cuFile):** moves GPU→NVMe DMA bypassing CPU
  staging and page cache. Decision rule from measured rates: GDS pays only
  when min(device, link) is NOT the D2H path — i.e. aggregate NVMe write
  bandwidth > aggregate D2H bandwidth, or host RAM cannot stage the ring
  (solved here by streaming, §4.1). On this host measured D2H (7 GB/s) >
  single-drive write (3.2 GB/s), so GDS gains ≈ 0 and costs: cuFile driver
  stack, `O_DIRECT` + 4 KiB-aligned IO, filesystem support matrix to verify
  on btrfs (GDS documents ext4/XFS-class support; btrfs is a bench gate,
  §6 B7), and loss of the CPU-side hash-while-write point (bytes never
  touch host RAM ⇒ part sha must be computed from a read-back or a GPU
  hash kernel — reintroducing the 2× pass GDS was meant to remove).
  **Verdict: NOT-DONE until a §6 B7 result shows aggregate NVMe > D2H.**
  Lessons that transfer without GDS: `O_DIRECT` avoids page-cache pollution
  (44 GiB of this host's cache is currently bench/test residue — loaders
  streaming 30 GiB parts through cache evict the training working set);
  aligned large writes (≥1 MiB) are what reach M1 rates; one fsync per
  part at close is enough (M10).
- **Retention-2 doubles both capacity and garbage IO:** at 35B-full the
  promotion copy traffic of retention (delete old step = metadata only)
  is free, but capacity (782 GiB, §1) forces either a bigger pool or
  retention-1 + offload. `copy_to` (remote mirror) as in current
  `checkpoint.py:265` re-reads+rewrites everything: at 3B-full that is a
  second 139 s (WAVE2-sync rates) — async writer should stream to the
  mirror from the ring instead of copying the committed step.

## 6. Decisive microbench spec (run before any format/async/GDS code)

All benches: repo-dir files on the target NVMe (never `/tmp` — tmpfs trap,
§0), delete after, report GB/s *and* s, ≥3 reps, median. Sizes scale to the
largest affordable; gates are pass/fail decisions, not vibes.

| # | Bench | Sweep | Decisive gate → decision |
|---|---|---|---|
| B1 | Sustained seq write+fsync | 64 GiB single file, 4 MiB chunks, marks per 4 GiB | If sustained (post-TurboWrite) < 1.5 GB/s → budgets in §2/§3 halve; re-derive before committing to interval targets. Also wrong-size risk: 2–8 GiB numbers (M1/M2) must not be extrapolated to 130 GiB saves until B1 passes |
| B2 | Cold read | 8 GiB file ≥2× RAM-cache-resident working set cycled, or `drop_caches` in a VM/root shell, or `O_DIRECT` reads | Cold rate replaces M5 in all load-side estimates; if < write rate, retention/download paths re-budget |
| B3 | Hash pipeline | sha256 / blake2b / (xxhash or BLAKE3 if available) × {1,4,8,16} threads × {hash-while-write from RAM, read-back} on 8 GiB | Adopt for parts if aggregate ≥ 2.9 GiB/s (device rate) — below that, hash stays the bottleneck and §2 optimized column is void. SPEC: also record whether `hashlib` releases GIL enough that writer thread + training threads coexist (see B5) |
| B4 | Format write rate at part scale | `torch.save` vs safetensors vs raw `writev`, 512 MiB parts ×16, +fsync each | Already 2.3× at 2 GiB (M3/M4); B4 confirms at part granularity incl. fsync-per-part. If safetensors ≥2× holds ⇒ reopen WAVE2 format choice (pay the dependency, or vendor a minimal raw-tensor writer: header JSON + aligned tensor blobs, no dep) |
| B5 | Async interference | Dummy compute kernel loop (fixed TFLOP/s) ± concurrent D2H snapshot of 8 GiB on copy stream + writer thread hashing/writing | Adopt §4.1 async iff compute slowdown ≤2% median. If >2% ⇒ writer-process variant (§4.4), retest. This bench also measures the true join stall vs the max(0,·) bound |
| B6 | CPU snapshot cost | `clone()` 8 GiB tensors, fork+CoW write-while-mutating | Picks §4.5 CPU variant; fork RSS spike must stay < free RAM headroom or clone wins by default |
| B7 | GDS gate | `cuFile` availability + write rate on target fs (btrfs here), 8 GiB GPU→NVMe, + read-back sha need | Adopt GDS only if (a) supported on the fs, (b) aggregate NVMe rate > measured D2H rate on the target node, (c) part-integrity plan replaces host-side hashing. Expected on this host: fail (b) ⇒ NOT-DONE stands |

Plus one integration probe (not a bench): WAVE2 §3 equivalence with async
snapshotting forced on — restored tensors must be bitwise equal to the
uninterrupted run (max diff exactly 0.0, CPU). Any nonzero diff = I1 (§4.3)
violated = async design wrong, regardless of speed.

## 7. Recommendations (ordered, each independently shippable)

1. **Kill read-back hashing (biggest single win, no format change):**
   hash-while-write from staged buffers, parallel across parts. 3B-full
   sync save 139 s → ~50 s even keeping `torch.save` + 8-thr hashing.
2. **Reopen part format with M3/M4 evidence:** safetensors (or a dep-free
   raw writer) at device rate cuts serialization 2.3×. Combined with (1):
   3B-full sync ≈ 11.5 s. This contradicts WAVE2 §0's v1 choice on new
   evidence; the shared-tensor objection (§2.3 M5) is handled by the
   existing clone-marking planner either way.
3. **Async streaming snapshot (§4.1):** removes the remaining stall at
   ≤3B (snapshot hides inside one step); at 35B-staged it removes ~50 s
   sync per stage-save. Land after (1) so the writer drains at device rate.
4. **Defer GDS and multi-writer** behind B7/B1 gates; neither helps a
   single-drive, hash-bound pipeline. Multi-writer becomes relevant only
   with FSDP-sharded state (WAVE2 §5 NOT-DONE) or ≥2 NVMe drives.

## 8. Assumptions register / NOT-DONE

- ASSUMED (unmeasured here): H100 300 TFLOP/s effective, 262,144 tok/step,
  70 TFLOP/s local-card effective, post-TurboWrite sustained write, cold
  read rate, CPU memcpy/clone rates, GDS-on-btrfs support. Each scales
  linearly in §2/§3 tables; §6 B1/B2/B6/B7 close them.
- NOT-DONE: async implementation, writer process variant, delta
  checkpoints for frozen shards, multi-step snapshot window, GDS,
  multi-writer partitioned save (all also WAVE2 §5 NOT-DONE except the
  first three, which this note adds).
- Power-loss durability (W6/D8) remains fsync-ordering argument only.

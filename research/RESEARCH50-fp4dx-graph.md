# RESEARCH50-fp4dx-graph: FP4 dx backward under CUDA graph segfaults in cuGraphLaunch

2026-12-13. Scope: root-cause research only; no code change. Source of truth for
the incident: `SPEED-100K.md:305-353` (bisect + refusal). Code refs are
`train/src/dormouse_train/...` unless stated. External search note: web search
returned no results and GitHub code search returned no usable hits for
`scaled_mm`+CUDA-graph combinations in other projects (tool degraded, §
"External" below); no other-project usage is claimed.

## 1. Known facts (measured, not inferred)

| # | fact | evidence |
|---|---|---|
| K1 | `fp4dx8192` and `fp4both8192` segfault (exit 139) in `cuGraphLaunch` replay; journal stops at `code_identity` | `SPEED-100K.md:307-310` |
| K2 | `fp4dw8192` and graph control (only `lowbit_backward` differs) run clean | `SPEED-100K.md:309-312` |
| K3 | Offender is dx only: `quantise_rows(g)` + `_scaled_mm(gp, dx_pack.t())`, `model/lowbit_mm.py:514-520` | `SPEED-100K.md:310-314`, `lowbit_mm.py:515-518` |
| K4 | Needs grad checkpointing on, 12 layers, >=3584 tok/step; ckpt-off and 3072-tok cells replay clean | `SPEED-100K.md:313-314` |
| K5 | Removing quantise launches (stale codes): clean. Torch-native quantiser instead of Triton: still segfaults | `SPEED-100K.md:320-321` |
| K6 | Persistent pack buffers: clean at M=4096, segfault at M=8192. Fresh packs: inverse pattern in small-vocab cells | `SPEED-100K.md:322,328-330` |
| K7 | Dense dx replacement: clean. Single dx GEMM op-level capture at M=8192: clean | `SPEED-100K.md:323-325` |
| K8 | `compute-sanitizer` memcheck on eager dx step: 0 errors. No kernel fault reproduces | `SPEED-100K.md:327-328` |
| K9 | Crash moves with allocation-pool placement, not with code defects | `SPEED-100K.md:328-333` |
| K10 | Current mitigation: load-time refusal of `cuda_graph`+dx/both in `config_validate.py:105-112` and `train/graph.py:164-173` (`_refuse`) | verified by reads 2026-12-13 |

## 2. What is unique about dx (code audit, why dw/forward survive)

- **B operand has its own builder.** Forward B is `_packed(...).t()` (contiguous
  `[N,K/2]`, `lowbit_mm.py:619-625,683`); dx B is `fp4_bwd.weight_pack(t)`
  (`fp4_bwd.py:753-759`): boolean-index nibble build, `.t().contiguous()` to
  `[K,N/2]`, then `.t()` again at the GEMM. No other GEMM in the step consumes
  a pack built this way.
- **A operand is freshly allocated inside backward, every call.**
  `quantise_rows` does two `torch.empty` (codes + swizzled scale) plus one
  Triton launch, grid `(M,)`, `BLOCK=_pow2(K)` up to 4096 (`fp4_bwd.py:420-443`).
  dw does the same shape of thing (`quantise_transposed`, `fp4_bwd.py:446-470`)
  and survives, so "fresh alloc in backward" alone is not sufficient.
- **dx scale state is per call-site and seeded lazily.**
  `_seed`/`_state` (`fp4_bwd.py:390-417`) allocate `state`/`rowmax` on first
  sight of a key, keyed by module. `step()` then runs the shift kernel and
  `unscale` mutates the GEMM output in place (`fp4_bwd.py:733-750`); dw shares
  this pattern.
- **dx output sizes are the largest transients in the backward.** Down-proj
  (`3072->768`) dx output is bf16 `[M,3072]`: 21.0 MiB at M=3584, 24 MiB at
  4096, 48 MiB at 8192, 96 MiB at 16384 (computed 2026-12-13). Up-proj dx A
  pack is 5.25 MiB at 3584, 12.0 MiB at 8192. The >=3584 threshold (K4) sits
  exactly where the down-proj dx output crosses 20 MiB.
- **Checkpoint recompute runs inside the capture.** Blocks use
  `checkpoint(..., use_reentrant=False)` (`model/model.py:714-720,764-766`);
  the captured body calls `loss.backward()` inside `torch.cuda.graph`
  (`train/graph.py:401-402,322`), so recompute kernels and their transient
  allocations are recorded as graph nodes, with host-side frees during
  capture driving pool reuse decisions.
- **`prepare()` force-rebuilds dx packs at the top of the captured body**
  (`lowbit_mm.py:436-437`, `quant.py:320-334` force path), replacing the
  warmup-cached tensors during capture. Forward packs get the same treatment
  and survive.

## 3. External rules that apply

- NVIDIA CUDA Programming Guide, CUDA Graphs (fetched 2026-12-13):
  graph memory nodes have GPU-ordered lifetimes; allocations whose lifetimes
  do not overlap **may share physical memory** (aliasing); relaunching while
  an unfreed allocation from another graph maps the same memory forces a
  remap; a pool trim operation is listed as a remap trigger; launching into a
  different stream than before can also remap. Physical memory cannot be
  allocated/mapped at instantiation.
- Same guide, stream capture: synchronising/querying a capturing stream or
  the legacy stream (without `cudaStreamNonBlocking`) during capture is
  invalid; some async APIs return errors under capture; invalid operations
  **invalidate the capture graph** (further use returns errors until capture
  ends). A host segfault at `cuGraphLaunch` (K1) on replay, with clean
  capture, is not the documented invalidation path, which points at driver
  graph execution walking node params, or a device fault surfacing at launch.
- PyTorch allocator facts used below (documented behaviour, not re-measured
  here): `torch.cuda.graph` captures into a private memory pool; allocations
  during capture come from that pool; `expandable_segments:True` changes
  segment mapping; large blocks get their own segments. `torch.cuda.empty_cache()`
  is called immediately before capture and after restore in this codebase
  (`train/graph.py:399,437`).
- Other projects: web search returned zero results for Triton+graph segfault
  and scaled_mm+graph queries; GitHub code search returned empty items for
  `_scaled_mm`, `float4_e2m1fn_x2`, and `scaled_mm`+graph queries. **No
  corroborating or contradicting other-project usage was found.** This is a
  search-tool limitation, stated plainly; do not cite external precedence.

## 4. Hypotheses, ranked, with discriminating probes

Probe budget: each <=30 min. "GPU-free" probes are static/offline; the rest
need one short GPU harness run (the existing GraphStep-style bisect harness
that produced `SPEED-100K.md:316-325` is the vehicle).

### H1 (highest): cuBLASLt FP4 node in a long captured sequence, specific to the dx operand set

For: dx is the only GEMM consuming `weight_pack` output (K3, §2); `_scaled_mm`
on Blackwell (SM120, RTX 5070 Ti) routes to cuBLASLt FP4, whose heuristic/
workspace handling under stream capture is library-internal opaqueness; dw and
forward use different B builders and output dtypes and survive (K2); removing
the quantise launches removes 117 A-pack alloc+launch sequences before the
GEMMs and goes clean (K5), consistent with seq-length/workspace interaction
rather than one GEMM. Against: a single dx GEMM captures clean at M=8192 (K7),
so it must be sequence/context, not the op alone.
Probe (GPU, 20 min): op-level harness, no checkpoint, no model: capture a
graph containing N=117 sequential dx GEMMs with distinct fresh A packs
(`quantise_rows`) and B from `weight_pack`; sweep N=1,8,32,117 and B-source
(`weight_pack.t()` vs forward-style `_packed().t()`), output fresh vs
preallocated. Discriminates: crash at N>threshold with weight_pack only =>
H1 confirmed; crash with both B sources => sequence/pool (H2/H3); clean
throughout => checkpoint context required (H2).

### H2: graph memory-node aliasing of checkpoint-recompute transients

For: checkpointing is required (K4); recompute allocations are freed on the
host during capture in an order the graph scheduler need not respect when it
parallelises independent nodes; fresh-vs-persistent placement inverts the
crash cell (K6, K9), the signature of lifetime-based physical-memory aliasing
(NVIDIA rule, §3). Against: same-stream capture normally chains dependencies;
aliasing should then be safe. The hole is any node (library kernel, memset,
workspace zeroing) whose dependency edges do not express the host-ordered
lifetime the allocator assumed.
Probe A (GPU-free, 15 min): lifetime spreadsheet from code: per projection
class, list every dx transient (A pack, A scale, B scale table, GEMM out,
unscale) with size at M=3584/8192 and its host free point in capture order;
mark pairs the allocator may alias (free-before-alloc) whose true graph
lifetimes overlap if the consumer node is reordered. Output: alias-candidate
pairs to target in Probe B.
Probe B (GPU, 25 min): 1-block checkpoint minimal: one checkpointed block
with dx at M=8192 in an otherwise eager model, captured whole; then all-12.
If 1 block crashes, H2/H1 sequence theories collapse to a small repro;
if only 12 blocks crash, node-count/pool-size scaling is the variable.

### H3: large-segment crossing at the 3584 threshold (20 MiB block)

For: threshold arithmetic in §2 (21.0 MiB at M=3584 for down-proj dx out);
placement sensitivity (K6/K9); NVIDIA remap triggers include pool trim, and
this codebase calls `empty_cache()` around capture (`graph.py:399,437`).
Against: M=3584 in K4 is tokens/step, and per-projection M depends on packing;
the equality may be coincidence. Up-proj A pack crosses 10 MiB only near
M=6827, so the two crossings predict different secondary thresholds.
Probe A (GPU-free, 10 min): table every shape class's dx transient sizes vs
M=1024..16384; mark 1/2/10/20 MiB crossings; compare against the observed
clean cells (3072 tok, ckpt-off, small-vocab fresh/persistent inversions).
Probe B (GPU, 10 min): placement perturbation only: insert one dummy alloc/
free of {1,5,20} MiB before capture (no code path change) and
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` run. Crash cell moves or
vanishes with allocator config alone => H3/H2 placement family confirmed and
H1 demoted; no change => H1/H4.

### H4: capture-time host work in the dx path (lazy state, Triton re-specialisation, library heuristic alloc)

For: `_state` allocates on first key sight (`fp4_bwd.py:397-405`); Triton
specialises on pointer alignment and int divisibility, so a kernel warmed on
ordinary-pool pointers can recompile when capture-pool pointers differ, and
compilation during capture performs forbidden host CUDA calls; cuBLASLt
heuristic selection may allocate during capture. Against: torch-native
quantiser still crashed (K5), which removes Triton JIT from the quantiser,
but not from the rest of dx (`_step_shift_kernel`, scale fill) nor cuBLASLt.
Probe (GPU, 15 min): capture the same body twice in one process (second
capture after a full first capture+replay cycle). If graph #2 replays clean,
warmup/specialisation state is the variable. Companion static check
(GPU-free, 5 min): grep the dx path for host reads of device values
(`.item()`, `float(tensor)`, bool on tensor) between capture begin/end —
none found in `lowbit_mm.py:514-520`/`fp4_bwd.py:420-443` by read audit;
`_seed` does an amax kernel but no host read.

### H5: alignment of pack/scale pointers differs capture-pool vs ordinary pool

For: Triton and cuBLASLt FP4 want 16-byte alignment; placement inversion
(K6) could be an alignment-bucket crossing rather than a size crossing.
Against: PyTorch caching-allocator block bases are 512-byte aligned in both
pools by construction; only slice reuse could misalign, and `torch.empty`
returns block bases.
Probe (GPU-free design, 5 min run-on-GPU): assert `data_ptr() % 16 == 0`
(and `% 512`) for every dx A pack, scale, dx_pack, and GEMM out during
warmup and capture in the H1 harness; correlate anomaly with crash cells.
Expected outcome is clean, which retires H5 cheaply.

### H6 (residual): driver/Blackwell FP4 graph bug requiring a vendor minimal repro

For: host segfault inside `cuGraphLaunch` with zero memcheck errors (K1,K8)
is driver-territory behaviour. Against: none of H1-H5 is yet excluded; H6 is
the residue after probes, not a first explanation.
Probe: only after H1 Probe reproduces outside the model. Package: minimal
harness, driver/CUDA/torch/Triton versions, `cudaGraphDebugDotPrint` dump,
capture-time CUPTI trace, crash-vs-pass placement table from H3 Probe B.

## 5. Fix candidates (in order of preference, not yet implemented)

| id | fix | kills | cost/risk |
|---|---|---|---|
| F1 | Keep the load-time refusal (`config_validate.py:105`, `graph.py:164`); production stays graph+dw/off or dx/both eager | symptom | zero risk; this is the shipped state (K10) |
| F2 | Allocator shaping: `expandable_segments:True` and/or remove the pre-capture `empty_cache()` (`graph.py:399`), plus pre-touch dummy blocks of dx sizes before capture | H3, partly H2 | hours; fragile by construction (placement luck), needs the §6 soak to accept |
| F3 | Static buffers for dx A pack, scale, and GEMM `out=` (persistent, preallocated before warmup) | H2 fresh-alloc aliasing | already partially falsified: clean 4096 / segfault 8192 (`SPEED-100K.md:322`); insufficient alone |
| F4 | Split capture: forward graph + eager backward containing dx (lose backward capture), or per-block graphs with dx outside | H1, H2, H4 all | days; loses part of the graph win; eager both measured only x1.048 vs eager control (`SPEED-100K.md:284`) |
| F5 | Replace cuBLASLt dx GEMM with an own Triton FP4 GEMM on static buffers (no library heuristic/workspace nodes) | H1, H4-library | days-weeks; only justified if H1 probe confirms library-node causation and dx value (§6) clears the bar |

## 6. Fallback acceptance criteria

Current fallback (accepted, K10): graph+dw/off in production; dx/both eager
only. Measured value of dx is small: whole-step x1.03 @8192, x1.075 @16384
(`SPEED-100K.md:126`), and fp4both quality gates failed on speed and loss
(G2/G3, `SPEED-100K.md:154-155`). The refusal may be lifted only when **all**
hold:

1. H1/H2 probes produce a minimal repro and the chosen fix (F2/F5) makes it
   pass, with the mechanism named (not placement luck).
2. Soak: 12-layer production geometry, checkpoint on, M sweep
   {3584, 4096, 8192, 16384} x 200 replays each, zero non-zero exits;
   `compute-sanitizer` memcheck **and racecheck** clean on a captured replay
   (memcheck alone was clean while crashing, K8).
3. Parity: replayed dx vs eager dx on a fixed batch, rel err within the G1
   band (0.116-0.120, `SPEED-100K.md:107`); counters `bwd_dx_fp4` fire per
   replay as recorded (no silent dense fallback).
4. Speed: >=1.05x vs graph+dw at the same window, same card state, bracketed
   by controls (repo rule, `SPEED-100K.md:16-17`). Below that, dx-under-graph
   is not worth re-opening regardless of correctness.
5. If H6 is reached: vendor bug filed with the H6 package and a driver
   version pinned in the refusal text; refusal stays until a fixed driver is
   qualified by criteria 1-4.

Next single action: H1 probe (20 min GPU) — it splits library-node causation
from checkpoint/pool causation in one harness.

## 7. H1 probe executed (2026-12-13, `tools/fp4dx_h1_probe.py`)

Protocol as run (H1 probe above, verbatim intent): op-level harness, no
checkpoint, no model; capture N sequential dx GEMMs (`quantise_rows` fresh
A pack + `_scaled_mm(gp, B, scale_a, scale_b, out_dtype=bf16)`), sweep
N=1,8,32,117 x B-source (`weight_pack(t).t()` vs forward-style
`weight_codes(t.t().contiguous(),'fp4').t()`) x output fresh/preallocated
(`out=` verified supported on torch 2.15.0+cu132). Each arm a separate
subprocess (segfault isolation); worker eager-runs the body as reference,
warmups 3x on a side stream, `empty_cache()`, captures, replays 3x, and
compares captured output vs eager (exact equality expected).

Stated harness choices: `module=None` in `quantise_rows` (stateless pack;
removes lazy per-module `_seed`/`step`/`unscale` — H4 territory — to
isolate library-vs-pool); B static (built outside capture) in primary
arms, matching the warmup-cached production path, plus one arm rebuilding
B inside the captured body (the `prepare()` force-rebuild pattern,
`lowbit_mm.py:436-437`); one static grad buffer reused across iterations
(fresh pack allocated per iteration, freed host-side after each GEMM, as
in production backward). Shapes: M=8192 (>=3584 threshold, K4/K7);
primary down-projection dx geometry contract 768 x out 3072 (48 MiB bf16
output transient), one arm up-projection 3072 x 768 (largest A pack).

Environment: RTX 5070 Ti (GPU0, SM12.0, the K1 card), torch 2.15.0+cu132,
Triton 3.9.0. GPU0 pinned only after verifying others' load 1084 MiB
(736+348 MiB compute apps, 1587 MiB total used of 16303 MiB) < 2 GiB;
no process killed. Pre-check also confirmed both B builders give
bit-identical GEMM output (maxdiff 0, eager relerr vs dense 0.116).

Results: all 11 arms rc=0, captured+replayed, finite, maxdiff vs eager
0.0 — N=1/8/32/117 x wp/fw fresh (8 arms), N=117 wp prealloc-out,
N=117 wp up-shape, N=117 wp B-rebuilt-inside. No segfault reproduced in
any arm. Wall 5.4-25.8 s/arm.

Verdict (H1's own discrimination rule): clean throughout => checkpoint
context required (H2). The 117-GEMM cuBLASLt sequence with fresh A packs,
both B builders, and fresh or preallocated outputs does not reproduce
at M=8192 without checkpoint recompute; library-node causation alone
(H1) is excluded as a sufficient cause. Remaining live candidates:
checkpoint-recompute transient aliasing (H2), allocator placement (H3,
untested here), capture-time host work in the full dx path (H4, excluded
from this harness by construction), driver residue (H6).

Next single action: H2 Probe B (1-block checkpointed minimal at M=8192,
then all-12). Fix indicated by the H2 verdict: F4 (split capture:
forward graph + eager backward containing dx, or per-block graphs with
dx outside). F5 (own Triton FP4 GEMM) is NOT indicated — H1 did not
confirm library causation; F2/F3 remain unproven placement bets.

## 8. H2 Probe B executed (2026-12-13, `tools/fp4dx_h2_probe.py`)

Protocol: real `GraphStep` capture (grad checkpoint ON, `lowbit_backward=dx`),
production config `configs/speed100k/fp4dx8192.toml` loaded through a temporary
copy with `cuda_graph=false` (the load-time refusal is bypassed in the probe
process, then the flag is set back on the frozen dataclass), model/optimizer/clip
built exactly as `Trainer.build` does (bf16 shadow, `AdamW8Bit` body-only graph,
`PerParamClip`), runtime window 8192 tokens unless stated. GPU0 pinned at
889-1215 MiB of others' compute load (< 2 GiB, no process killed). RTX 5070 Ti,
torch 2.15.0+cu132, `DORMOUSE_KDA_FLA=0` (no fla install on this box; eager KDA
is the same checkpointed dx graph). Each arm a fresh subprocess; rc -11 is
SIGSEGV at replay.

| arm | what changed | rc | repro |
|---|---|---|---|
| mini12 | smaller model (vocab 1024, fp32, plain AdamW in graph), seq 3584 | 0 | N |
| prod8192 | production faithful (a) | **-11** | **Y** |
| prod4096 | production at a 4096-token window (2 packed docs) | 0 | N |
| prod_ckptoff | checkpoint off (control) | 3 | OOM at `cuGraphInstantiate`, inconclusive |
| prod_dxoff | `lowbit_backward=off` (control) | 0 | N |
| prod_pool | (b) explicit graph pool handle | **-11** | Y |
| prod_preout | (c) persistent `out=` for the dx GEMM | **-11** | Y (see caveat) |
| prod_rev | (d) block traversal reversed | **-11** | Y |

`prod8192` reproduced the incident exit 139/SIGSEGV in 40 s; `prod4096` is clean,
so the token-count threshold is reproduced (4096 clean, 8192 crash). Checkpoint-off
cannot be measured at this scale (activations exceed the card), which is itself a
confirmation that the captured backward is the checkpointed one.

Verdict: **H2 (pool aliasing of checkpoint recompute transients) is not
confirmed.** An explicit pool handle, inverted recompute order, and static dx
GEMM outputs all leave the SIGSEGV intact. H1 is already excluded (section 7),
H3 (allocator placement) stays live, H6 is the residue. Caveat on (c): the
persistent buffers were keyed by module/slot/geometry but torch still resized
them on some calls (shape collision), so this arm is "static buffers with
resize", not a pure static-out arm; it agrees with K6's persistent-buffer
inversion rather than contradicting it.

Fix indicated: **F4** (split capture: forward graph + eager backward containing
dx, or per-block graphs with dx outside). F2 and F3 are not indicated by these
perturbations, and F5 is not indicated because H1 stayed clean.

## 9. F4 implemented and gated (2026-12-13, `wt-v3` branch, `GraphStep(split_backward=True)`)

Scope: forward-only capture in `src/dormouse_train/train/graph.py` (760 lines after the
change), tests in `tests/test_fp4dx_split.py`, no commit. GPU: RTX 5070 Ti (GPU0) shared
at 1034-1279 MiB of others' compute load (< 2 GiB, no process killed), tests run with
DORMOUSE_ALLOW_SHARED=1.

Design as built:
- `split_backward=True` captures ONLY the forward (pinned H2D batch copy,
  `quant.prepare` + `lowbit_mm.prepare`, autocast loss) into the CUDAGraph. The autograd
  graph built at capture is retained; `step()` replays, then runs
  `loss.backward(retain_graph=True)`, `scale_grads`, per-parameter cap, finite mask +
  scrub, clip and `optimizer.step()` eagerly. `_report_split` credits the forward
  constants measured at capture plus the live backward counters.
- The retained graph needs two repairs: activation pack caches cleared before each
  backward (they key on `_version`, which a replay does not bump), and the
  parameter/buffer version counters rewound to capture-time values
  (`_unsafe_set_version_counter`, a private API marked `ponytail:`) because the
  optimizer writes parameters in place between two backwards.

Measured (2-layer 64-dim model, grad checkpoint on, 3 steps, split vs an independent
eager model, same seed):
- dense: loss and norm match exactly (8.26562/8.26562, 7.88965/7.88965,
  7.49316/7.49316), weights bit-identical after each step.
- `weight_qat=ternary_native`, lowbit off: exact over 3 steps.
- `lowbit_mode=fp4`: step 1 exact (8.26660 both), step 2 diverges (split 7.95605 vs
  eager 7.89062; norm 11.885 vs 13.044).

Why the fp4 arm cannot be split this way (not a CUDA-graph bug): a second backward
through one retained autograd graph fails in plain eager PyTorch as soon as the
optimizer has written a saved parameter in place (`RuntimeError: one of the variables
needed for gradient computation has been modified by an inplace operation`; reproduced
with no graph involved). The version rewind gets past that check, but the fp4 backward's
custom Functions unpack `ctx.saved_tensors`, which releases them on the first backward,
so the second has nothing to read. Changing that needs `model/quant.py` or
`model/fp4_bwd.py` (save copies, out-of-place parameter updates), outside this task's
edit scope.

Acceptance under section 6:
1. No: no split that carries dx; the blocker is autograd graph reuse across in-place
   optimizer updates, not a named fix.
2. Partial: 20 captures x 3 replays plus a 200-step run passed with no segfault, but on
   the dense/weight-STE arms, not the dx arm; racecheck not run (no dx arm to check).
3. Not measured for dx.
4. Predicted fail, NOT measured: the split captures the forward only, while the
   graph+dw fallback captures forward, backward and optimizer; the doc's own eager-dx
   values (x1.03 @8192, x1.048 eager both) leave no room for >=1.05x over a full graph.
5. n/a.

Refusal decision: stays. `config_validate.py` is unchanged; `graph.py::_refuse`
(line 89) keeps the full-capture dx/both refusal and now also refuses the split itself
for any `lowbit_mode != "off"`, so the unsound arm cannot be run by accident. The split
path is explicit and serves the dense/weight-STE arms only.

Tests: `tests/test_fp4dx_split.py`, 5 CPU + 3 GPU.

Next single action: none for F4. Per-block graphs with dx outside would need model-level
changes, and criterion 4 still predicts they lose to graph+dw.

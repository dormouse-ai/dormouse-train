# RESEARCH50 (R37): torch.compile + CUDA-graph break-elimination map — compile-only mandatory path

2026-12-13. Input measured: `ENGINE-COMPILE.md` (2026-12-12, perf-branch audit + CPU/GPU-tiny pilot).
Directive applied: compile is the sole execution mode; no fallback flags in core, no eager twin
per op. All file:line below re-verified on current `app/` HEAD `8a08e6d` (diverged from
`origin/master@97f5c1b`); where master already differs from the audited branch, that is stated.

## 0. Verdict (one composition, measured constraints)

```
model.compile(backend="inductor", mode="default", dynamic=False, fullgraph=True)   # inside
  └─ outer manual capture: torch.cuda.CUDAGraph over zero_grad→fwd→CE→bwd            # outside
       (StepGraph, train/graph.py) — warmup 3× off-graph, then capture once
epilogue (clip decision, optimizer, counters snapshot, journal) stays outside, device-tensor fed
```

- `mode="reduce-overhead"` (cudagraph trees) **inside** an outer capture: MEASURED crash,
  `cudaErrorStreamCaptureInvalidated` at `capture_end` (`ENGINE-COMPILE.md:98`). Mechanism:
  trees run their own capture/record on the ambient stream; a capture cannot nest.
  PyTorch primaries agree: trees own capture, memory pool, and generation heuristics
  (`docs/2.15/.../torch.compiler_cudagraph_trees.html`: "Reasons for Skipping CUDAGraph",
  "Limitations"). `reduce-overhead` alone is therefore **not** the training path; sandbox only.
- Compile-alone (either mode) at GPU tiny: MEASURED slower than eager — 0.76× default,
  0.48× reduce-overhead, 11 breaks / 61 resumes / 235 frames (`ENGINE-COMPILE.md:95-96`).
  After the rewrites in §2 the break count should collapse; until measured at prod shape,
  compile-alone speed is unproven, not promised.
- Ceiling over current production (graph-only): **≈1.03–1.05× ESTIMATE** (arithmetic in
  `ENGINE-COMPILE.md:180-203`: outside-replay work = adamw8bit 3.6% + EMA 1 launch/dtype;
  55% non-GEMM is kernel compute, capped ×1.54 with free GEMMs). Measured stack vs eager
  today: graph ×1.44 (`GRAPH-1.44.md:9-10`). Compile's value here is single-path simplicity,
  not speed. The unmeasured arm that settles the composition is `mode=default` + outer graph
  (`tools/bench_step.py`, queued `ENGINE-COMPILE.md:119-123`) — Gate G0 below.

Inductor knobs (build-time constants of the engine package, never user config):
`dynamic=False`; with an outer capture present, `torch._inductor.config.triton.cudagraphs=False`
so Inductor emits partitioned Triton kernels and does not re-enter capture. `graph_partition`,
`cudagraph_support_input_mutation`, `cudagraph_skip_dynamic_graphs` are trees-only knobs and
stay unset on this path. Compile via `nn.Module.compile` (not the `torch.compile` wrapper):
the wrapper renames parameters `_orig_mod.…` and breaks name-based optimizer routing
(`train/compiled.py:49-64`).

## 1. Break-elimination map

| # | Site (current HEAD) | Mechanism of break | Elimination (primary technique) | Gate |
|---|---|---|---|---|
| 1 | KDA `bool(flag)`: `attn_variants/kda.py:360`, called from `:270-271` behind `is_current_stream_capturing()` | `bool(tensor)` → `Tensor.item()` host sync; dynamo graph-breaks (measured, `ENGINE-COMPILE.md:130-134`); also illegal inside any capture | Delete the read from forward entirely. Flag already lands in a device buffer (`:351` `\|=`); read it once at the step boundary in the trainer/graph epilogue (ENGINE-PRO R3). The `capturing` probe goes too: under the single path there is no uncaptured forward | G1 |
| 2 | Ternary/A4 quant cache: perf-branch python-dict cache (`ENGINE-COMPILE.md:141-145`, `quant.py:337` then) hit `recompile_limit` | Guards on changing shapes/identity → recompile per step → silent eager fallback | Preallocated static code buffers per module at build, invalidated by an on-device step counter compared inside the region — or recompute codes per forward. **Master already recomputes**: `tsct.ternarized` (`tsct.py:147-149`) has no dict cache. Remaining hazards on master: python-global counters (`tsct.py:83,141-142`) and per-forward env reads (`tsct.py:67-79`) → hoist flags to build-time module attrs; move counters to a device tensor (R3) | G2 |
| 3 | MoE dispatch shape: perf-branch `torch.nonzero` (`moe.py:170` then) | Data-dependent output shape = unbacked symint: dynamo can compile it (probe: 0 breaks, `ENGINE-COMPILE.md:109-111`) but neither fixed-address outer capture nor cudagraph trees can replay it (trees skip free unbacked symbols) | Fixed-capacity buffers + device count + masked/gather reads; no `nonzero` in region. **Master already does this**: capacity is a pure formula (`moe.py:453-465`), static pass grid (`:664-668`), trash-row masking (`:526,545`), overflow as device flag (`:519-520`). Spec: core mandates `fixed_passes=MAX_DISPATCH_PASSES`; the data-dependent `_passes` host read (`:685`) lives only in the anchor/verify twin. Router collapse surfaces via the overflow flag at the boundary, not mid-graph | G3 |
| 4 | Python side-effect counters in forward (`model.py`, `blocks.py`, `ffn.py`, hybrid/csa/dsa `counters.count`, hooks) | Dynamo cannot trace side effects on a Python object; each call specialises/breaks the region (`assemble.py:170-174` documents this) | Compiled forward takes `counters=None` (already the contract: `assemble.py:174`, `graph.py:217`); receipts move to the boundary: `compile_graphs` from dynamo's own counters (`compiled.py:85-108`), graph replays, device counter tensor snapshot (R3). A mechanism counter that reads 0 after a compiled step is `MissingReport`, never silence | G1, G4 |
| 5 | Opaque kernels (bank, sparse attn, Triton launch sites) | A raw Triton/custom launch inside traced code breaks dynamo at the launch site | Keep them behind `torch.library.custom_op` + `register_fake` (one node in the graph). Tag `torch._C.Tag.cudagraph_unsafe` **only** if the op truly syncs/copies to host — it then skips cudagraph unless partitioned. Existing refusal stands: any kernel-named break fails capture (`graph.py:153-189`, `_KERNEL_BREAKS`) | G4 |
| 6 | Host scalars in epilogue: `isfinite`/`float(loss)`/clip norm (`train/step.py:196,199-200`, `host_scalar:81`) | Host read inside captured region = hard capture error | Not in the compiled region by construction: compiled body returns device tensors; the one declared seam (`host_scalar`) reads once at the boundary. Device-side firewall (multiply-by-zero gate, `step.py:27-28`) stays; lr/clip/step scalars become device tensors written pre-step (R2) | G4 |
| 7 | In-place mutation: `zero_grad(set_to_none=False)` (`graph.py:210`), `index_add_` (`moe.py:554`), buffer `\|=` (`kda.py:351`), `ids.copy_` (replay, `graph.py:279`) | Trees skip functions mutating eager inputs (docs: Input Mutation Support); a manual outer capture records mutation fine | On this path mutation is legal because the outer capture owns recording: parameters/buffers/static input buffer only. `ids` mutation happens outside replay via the pinned static buffer, never inside the compiled body | G4 |
| 8 | RNG: generator-drawn stochastic rounding (A4 SR), `run_and_save_rng_state` | Truely random/host-drawn state cannot be captured; trees list `run_and_save_rng_state` as cudagraph-incompatible | All RNG on device: Philox/counter-based with a per-step offset **tensor** (ENGINE-PRO R6); SR becomes a deterministic hash of `(step_tensor, index)` inside the kernel. Host draws per step are refused in core | G1 |
| 9 | fp4 `dx` backward | MEASURED refusal: segfaults `cuGraphLaunch` on replay at prod shapes, cause open (`config_validate.py`, `ENGINE-COMPILE.md:161-168`) | Excluded from core until root-caused. `dw`/dense backward is the compiled path. `dx` lives in `sandbox/`; promotion = wholesale replacement of `dw`, never a flag | load refusal |

Notes on rejected techniques:

- **`capture_scalar_outputs=True`** (`torch._dynamo.config`, break GB0124) makes `.item()` capturable
  by lifting an unbacked symint — it does not remove the sync, and it cannot express this project's
  refusal semantics (loud boundary errors). Rejected for #1/#6; boundary reads only.
- **`torch.cond`** (2.12+: capturable data-dependent control flow, CUDA-graph conditional nodes)
  is real but unnecessary here: every data-dependent branch in the core stack is either deletable
  (#1), formula-sized (#3), or a boundary decision (#6). Use only if a future op genuinely needs
  in-graph branching with both arms warmup-recorded.
- **Cudagraph trees as the training mechanism**: rejected above (nesting crash + measured
  compile-alone loss + generation/pool heuristics tuned for inference-style iteration).
  `torch.compiler.cudagraph_mark_step_begin()` belongs to that arm only.

## 2. Composition order (build sequence, one path)

1. Build model with static shapes; all buffers (batch, codes, MoE capacity, counters, scalars) allocated at build. Any shape change = new engine instance, not a recompile.
2. `compiled.enable(model, fullgraph=True)` — `nn.Module.compile`, `backend="inductor"`, `dynamic=False` (`compiled.py:49-64`). Fullgraph is the point: a break in core is a defect, not a region split.
3. Warmup 3× off-graph on a side stream (`graph.py:223-235`): lazy buffers grow, kernels compile.
4. Assert proof before capture: `unique_graphs ≥ 1` and zero kernel-named breaks (`compiled.require_graph:151-167`, `graph.py:169-189`); zero graphs = eager under a compiled name = `LoudError`.
5. Capture once into the outer `CUDAGraph` (`graph.py:237-267`, sync-debug names the offending op). Inductor must not re-enter capture (knob in §0).
6. Replay per step: `ids.copy_` into the static buffer → `graph.replay()` → epilogue reads device scalars/flags once (`host_scalar`, KDA flag, MoE overflow, counter snapshot).

Optimizer: compiled as its own unit over preallocated state (no per-step rebinding); until then
it remains the one eager-after-replay piece — stated, not hidden (`ENGINE-COMPILE.md:169-175`).

## 3. Measured gates (PASS requires the command output, not the claim)

| Gate | Command | PASS criterion |
|---|---|---|
| G0 composition settles | `tools/bench_step.py --config configs/production.toml --steps 50` (mode=default + outer graph, GPU) | No capture crash; tok/s ≥ graph-only baseline; parity vs eager within 6.2e-3 self-noise band |
| G1 zero breaks, core stack | `TORCH_LOGS=recompiles,graph_breaks tools/compile_bench.py --preset small --device cuda --steps 200 --probe` | `graph_break=0` for hybrid-KDA + MoE-capacity configs; KDA `bool` and quant recompile gone from log |
| G2 no recompile loop | 200-step compiled run, dynamo counters via `compiled.proof()` (`compiled.py:105-108`) | `unique_graphs` stable (==1 per region), frames do not grow per step, wall < `COMPILE_BUDGET_S=600` (`compiled.py:42`) |
| G3 MoE fixed shape | probe `moe-capacity` + boundary overflow check | 0 breaks; `moe_pad_rows` bounded by `MAX_PAD_RATIO`; collapsed-router fixture sets overflow flag and refuses at boundary |
| G4 capture integrity | `StepGraph.capture` proof (`graph.py:169-189`) + sync gate grep over engine core (`.item(`, `bool(tensor)`, `float(tensor)`, `.cpu(`, `synchronize`) | graphs ≥1, no kernel-named breaks, capture succeeds, `replays()>0` after steps |
| G5 parity | CPU tiny `verify/compile_smoke` + GPU tiny probe | step-0 loss rel ≤ 2.7e-4-class (measured tiny GPU, `ENGINE-COMPILE.md:100-101`); kernel parity vs eager twins ≤1e-6 in `verify/` |

CI placement: G5-CPU and the sync grep in `make check` (~2 min); G0/G1/G4 GPU arms on the
self-hosted runner when a card is free. A compile that falls back to eager must fail loudly.

## 4. Discrepancies vs ENGINE-COMPILE (master HEAD `8a08e6d`)

- MoE `nonzero` (#3) and ternary dict cache (#2) are **already eliminated on master** — the
  rewrites specified there have landed in different form (formula capacity; recompute-per-forward).
  The remaining live break is #1 (KDA `bool` at `kda.py:360` via `:271`), plus the general
  counters/global-state hazards in #2/#4.
- `ENGINE-COMPILE.md` line refs for `kda.py`/`quant.py:337`/`moe.py:170` are perf-branch
  locations; current equivalents are cited in §1.
- NOT MEASURED anywhere yet: `mode=default` inside outer capture at prod shape (G0), GPU
  `kernels/` parity, small/prod compile walls. Do not quote 1.03–1.05× as a measurement —
  it is an ESTIMATE ceiling from outside-replay shares.

## 5. Files this spec touches (implementation order)

`attn_variants/kda.py` (#1) → `tsct.py`/`quant.py` flags+counters (#2) → `moe.py` mandate
`fixed_passes` in core config validation (#3) → `train/compiled.py` (fullgraph default-on for
core enable, `cudagraphs=False` knob at build) → `train/graph.py` (boundary reads for KDA flag +
MoE overflow after replay) → `verify/compile_smoke` + sync gate. `dx` stays refused at load.

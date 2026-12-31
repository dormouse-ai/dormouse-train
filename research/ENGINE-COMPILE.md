# ENGINE-COMPILE: compile as the single step path — audit, pilot, blockers

2026-12-12. Owner amendment integrated: compile is THE execution mode for the
step body in the new engine, not a flag beside eager/graph variants. Eager
lives only in the external `verify/` harness. Every function has exactly one
implementation, always active; variants live in `sandbox/` and are promoted
by replacement. Sections 6–7 are written under that rule: no fallback flags
are proposed anywhere; a submodule that cannot compile gets a named rewrite.

## 0. Verdict

- `compile(mode=reduce-overhead)` **inside** an outer `GraphStep` capture is
  measured **broken**: capture dies at `capture_end` with
  `cudaErrorStreamCaptureInvalidated` (the trees' internal capture conflicts
  with the outer one) — §3.2. Compile-alone is measured **slower than eager**
  at tiny scale (11 graph breaks, 61 resumes fragment the graph). The
  single-path design therefore cannot be "reduce-overhead + outer graph"
  as-is; §7 specifies the composable form (outer capture is the graph
  mechanism; compile inside it runs `mode=default` inductor kernels — that
  arm is in `bench_step.py` and still queued on GPU, §3.2).
- Blockers with named rewrites: KDA host read (measured break),
  ternary code cache (measured recompile_limit), MoE dispatch shape,
  fp4 `dx` segfault — §4.
- Expected gain of compile **over current production (graph-only)**: ~1.00–1.05×
  (estimate, arithmetic in §5). The 2–3× figure is measured against eager;
  the graph already banked 1.44× of it. The remaining wall is kernel work
  (55% non-GEMM), which compile does not remove.

## 1. Audit: current PyTorch mechanism usage (src/, file:lines)

| mechanism | state | evidence |
|---|---|---|
| `torch.compile` | exists, default-**off**, mode unset (=`default`), `dynamic=False` | flag `config.py:575-576` (`torch_compile: bool = False`); call `train/trainer.py:344-347` `torch.compile(model.loss, dynamic=False)`; loaded at `config_load.py:544-545`; journalled empty at `trainer.py:420`. No production/speed100k config sets it (only `configs/archive/*` set `false`) |
| `torch.cuda.CUDAGraph` direct | inference decode only | `model/decode.py:259` (`self.graph`), `:764` (`torch.cuda.CUDAGraph()`) |
| cudagraph trees (`mode="reduce-overhead"`) | **never used** (0 hits for `mode=` compile options in src/) | grep §1 table row above; the only compile call passes no mode |
| whole-step custom graph | production path | `train/graph.py:177` `GraphStep`, capture body documented `:3-6` (H2D copy, zero_grad, fwd+chunked CE, bwd, clip, optimizer step in one `cudaGraphLaunch`); built `trainer.py:450-467`; `configs/production.toml:70` `cuda_graph = true` (also all `configs/speed100k/*.toml`) |
| `channels_last` | **never used** (0 hits) | — |
| TF32 (`allow_tf32` / `set_float32_matmul_precision`) | **never set** (0 hits); matmuls run bf16 autocast + fp32 default precision | autocast `train/step.py:117-121` |
| cudnn benchmark/deterministic | **never set** (0 hits) | — |
| `_inductor` config knobs | **never set** (0 hits) | — |
| `torch.jit.script` / `torch.jit` | **never used** (0 hits) | — |
| foreach optimizer impls | default only: `AdamW` built with no `foreach`/`fused` args (`optim/muon.py:226-230`; graph arm `trainer.py:60-66` `capturable=True`) → torch defaults (foreach auto on CUDA, fused=False). Manual `_foreach_mul`/`_foreach_powsum` in ternary scale path (`model/quant.py:79,448`) | — |
| fused optimizer impls | no `fused=True` anywhere; fusion exists as custom kernels: 8-bit bucket (`optim/eightbit_triton.py`), EMA (`train/ema.py:79` `_fused`), gradclip (`train/gradclip.py:102` `_fused`) | — |
| pinned memory + non_blocking (data path) | **absent in `data/`** (0 hits); present only at graph boundary and optimizer staging: pinned batch `train/graph.py:44-46`, pinned 8-bit state `optim/eightbit.py:126-128`, pinned ptr table + `non_blocking` copy `optim/eightbit_triton.py:310,344`, pinned host table `train/paramtail.py:97,137`. Eager step copies blocking: `trainer.py:615-618` `x.to(device)` | — |
| static input buffers for capture | yes: pinned `host_x/host_y` copied per replay (`graph.py:453-454`), static loss buffer read at `:440-442`; capture warmup + in-place restore `:37-42` | — |
| dx + graph refusal | refused at load | `config_validate.py:105-114`: fp4 dx backward "segfaults cuGraphLaunch on replay at production shapes (12 layers, >=3584 tokens/step, grad checkpointing on)"; dw-only and dense capture clean. Note `configs/speed100k/fp4dx8192.toml:31,75` sets `lowbit_backward="dx"` **and** `cuda_graph=true` — that config as written fails validation |

Background claims re-verified: graph vs eager ×1.44 MEASURED (2,534 → 3,637
tok/s, 3.233 s → 2.252 s/step) `research/GRAPH-1.44.md:9-10,19`; non-GEMM 55%
of step (718 ms step, 396 ms non-GEMM fwd+bwd; free GEMMs cap at ×1.54)
`research/SPEED-100K.md:33-34,50-51`; `kernel/` budget 1,800 LOC
`research/ENGINE-PRO.md:71`.

## 2. What runs outside the captured step today (compile's only headroom)

Captured: H2D, zero_grad, fwd, bwd, clip, and — on the plain-AdamW arm — the
optimizer step (`graph.py:3-6`). Outside every replay:

- `adamw8bit` optimizer step, eager after replay (`graph.py:54-60,456-458`):
  state rebinding + generator-drawn stochastic rounding cannot be captured.
  Share of step: AdamW8Bit 3.6% (`SPEED-100K.md:51`).
- EMA weight-average update (`trainer.py:638-639`): fused kernel, one launch
  per dtype after replay — launch gap only.
- Next-batch build + host copies on the eager path (`trainer.py:615-618`);
  on the graph path the H2D is inside the replay from the pinned buffer.
- Eval/heldout entirely eager (`eval/`), checkpointing, journal flush.

## 3. Bench pilot: `tools/compile_bench.py`

Fresh same-seed model + fixed synthetic batch per arm, capturable AdamW,
arms `eager / graph / compile-default / compile-reduce / compile+graph`
(`compile+graph` = reduce-overhead inside an outer `GraphStep` capture — the
owner's composition question). Per arm: step-0 loss parity vs eager, tok/s
after warmup, compile wall (warmup phase), peak VRAM, dynamo counter deltas.
`--probe` compiles `model.loss` on five configs (hybrid KDA+GQA, MoE capacity,
MoE token-choice, ternary+fp4dw, ternary+fp4dx) and prints break reasons.

### 3.1 Measured: CPU tiny smoke (2026-12-12, preset `tiny`: 2 layers d64, KDA+GQA, loop×2, batch 2×seq16, 5 timed steps, 2 warmup)

| arm | step-0 loss | ms/step | vs eager | warmup (compile wall) | parity vs eager |
|---|---:|---:|---:|---:|---:|
| eager | 7.516629 | 3794 | 1.000× | 8.95 s (2 untimed steps) | — |
| compile-default | 7.516629 | 4629 | 0.820× | 79.4 s | rel 0.0 |
| compile-reduce-overhead | 7.516629 | 3830 | 0.991× | 61.0 s | rel 0.0 |

CPU inductor timings do **not** transfer to CUDA (no cudagraph trees on CPU;
the numbers prove parity + break behaviour only). Graph arms skipped on CPU
by construction (`GraphStep` capture needs CUDA).

### 3.2 Measured: GPU tiny (2026-12-12 ~22:15, GPU1 pinned, preset `tiny`, 200 timed steps/arm, 3 warmup)

| arm | step-0 loss | ms/step | tok/s | vs eager | vs graph | compile wall | dynamo counters |
|---|---:|---:|---:|---:|---:|---:|---|
| eager | 7.514907 | 203.64 | 157 | 1.00× | — | — | — |
| compile-default | 7.516951 | 269.11 | 119 | 0.76× | 0.037× | 188.1 s | graph_break=11, resumes=61, frames=235 |
| compile-reduce-overhead | 7.516951 | 427.03 | 75 | 0.48× | 0.023× | 100.4 s | graph_break=11, resumes=61, frames=235 |
| graph (production shape) | 7.514907 | 9.88 | 3,239 | 20.6× | 1.00× | capture ~0.03 s warmup | — |
| compile-reduce + outer graph | — | crash | — | — | — | — | `cudaErrorStreamCaptureInvalidated` at capture_end |

Parity: compile step-0 loss vs eager rel = 2.7e-4 (inside the 6.2e-3 eager
self-noise band, `GRAPH-1.44.md:32-38`). Tiny scale is launch-bound, so the
graph's 20.6× over eager exaggerates the production ratio (measured ×1.44
at 191M, `GRAPH-1.44.md:9-10`); the ordering compile < eager < graph and the
capture crash are the transferable facts. Peak VRAM tiny ≈0.03–0.04 GiB all
arms (32 tok/step; meaningless at prod shape).

GPU probe (same window, `hybrid-kda-gqa` + `moe-capacity` rows only):
hybrid OK with **1 break** (`Tensor.item()` = `kda.py:288`); moe-capacity
tiny compiled with **0 breaks** — dynamo captures `nonzero` via unbacked
symints for compile-alone, but a data-dependent output shape still cannot
replay in a fixed-address outer graph (§4 item 3). Remaining probe rows
(moe-eager, ternary-fp4dw, ternary-fp4dx) NOT MEASURED: the probe crashed
on an invalid dispatch name (`token_choice`; valid: `eager`/`capacity`,
`moe.py:63` — fixed in the script) and GPU1 was reoccupied mid-probe, so
later rows would have run under contention. `small`/`prod` presets and the
`mode=default`+outer-graph arm (`tools/bench_step.py` `compile+graph`)
remain queue-ready:

```
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -u tools/compile_bench.py --preset small --device cuda --steps 200 --probe
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -u tools/compile_bench.py --preset prod  --device cuda --steps 20
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -u tools/bench_step.py --config configs/production.toml --steps 50
```

## 4. Graph breaks and recompiles: exact blockers and rewrites

Measured on the CPU pilot (dynamo log): exactly **one** distinct break site
and **one** recompile-limit frame across both compile arms.

1. **KDA host read — graph break (measured).** `model/kda.py:288`
   `if not capturing and bool(self._alpha_floor_hit):` — `bool(tensor)` forces
   a `Tensor.item()` sync; dynamo breaks the graph there (log: "Graph break
   from `Tensor.item()`", suggesting `capture_scalar_outputs`). Also
   `torch.cuda.is_current_stream_capturing()` at `:285` becomes a guard.
   **Rewrite:** delete the read from forward. The floor-hit flag already
   lands in a device buffer (`:283-284` comment; `graph.py:19-21` relies on
   this); count `alpha_clamped` from that buffer at the step boundary in the
   trainer (ENGINE-PRO R3 pattern: counters read only at boundaries), and
   drop the `capturing` probe — under the single compiled+captured path
   there is no uncaptured forward to special-case.
2. **Ternary code cache — recompile_limit (measured).** `model/quant.py:337`
   `cached_ternarized`: python dict cache keyed on tensor identity +
   `shadow._version` (`:349-364`); dynamo guards parameter shapes and hit
   `config.recompile_limit (8)` ("expected 64, actual 32" on
   `_codes['weight'][0]`), after which the frame silently runs eager.
   **Rewrite:** preallocate code buffers per module at build (static shape,
   device tensor), invalidate by an on-device step counter compared inside
   the compiled region — or recompute codes per forward; `train_step`
   already packs once per step via `quant.prepare` (`train/step.py:111`),
   and inside a captured replay the pack runs once per replay anyway. The
   python dict cache goes to `verify/` if parity needs it.
3. **MoE capacity dispatch — data-dependent shape.** `model/moe.py:170`
   `torch.nonzero(match.any(dim=-1))` produces a token-count-sized tensor:
   shape depends on device data, which neither cudagraph trees nor an outer
   capture can replay (fixed addresses/shapes). **Rewrite:** fixed-capacity
   buffers with a device-side count tensor and masked/gather reads (no
   `nonzero` in the compiled region); the count is consumed on device.
   Until that rewrite lands, MoE-capacity stays out of the engine core
   (sandbox variant only) — the compiled path's MoE, if any, is the
   fixed-buffer form. (`--probe` on GPU will confirm the break text.)
4. **fp4 `dx` backward — cannot be captured (measured refusal, cause open).**
   `config_validate.py:105-114`: segfaults `cuGraphLaunch` on replay at
   production shapes, no kernel fault under compute-sanitizer, moves with
   pool layout. **Decision under the single-path rule:** `dx`/`both` are not
   engine-core arms. `dw` and dense backward are the compiled path
   (production already runs `lowbit_mode="off"`, `production.toml:26`);
   `dx` continues as a sandbox experiment until the segfault is
   root-caused, and is promoted only by replacing `dw` wholesale.
5. **Optimizer outside capture (structural, not a break).** adamw8bit's
   step runs eager after replay (`graph.py:456-458`) because state tensors
   are rebound per step. Under compile-as-path this is the one place the
   "single path" needs care: compile the optimizer step as its own compiled
   unit with preallocated state buffers (ENGINE-PRO `kernel/` contract:
   `eightbit_triton` batched update, coeff-table pattern
   `eightbit.py:736-760`) — same rule, no eager twin in core.

Everything else in the tiny hybrid stack compiled: the loss closed over
KDA chunk loops, GQA, loop×2 passes and chunked CE with parity rel 0.0.

## 5. Where compile helps here: the arithmetic

- vs eager, graph MEASURED ×1.44 (`GRAPH-1.44.md:9-10`: 2,534 → 3,637 tok/s).
  That is the launch-overhead removal the 2–3× expectation refers to —
  already banked by the production graph.
- Compile over graph can only close launch gaps **outside** the replay:
  adamw8bit optimizer step (3.6% of step, `SPEED-100K.md:51`), EMA update
  (1 launch/dtype, `trainer.py:638-639`), eval. Ceiling ≈ those shares:
  even perfect closure is ≈1.03–1.05× over production, and the 55% non-GEMM
  wall is kernel compute time, not launches (`SPEED-100K.md:33-34`: free
  GEMMs cap the step at ×1.54 ≈ 38k tok/s clean).
- Inside the replay, compile's remaining lever is kernel fusion of the
  non-GEMM chains (norms, quantise epilogues) — real work, but it is the
  `kernels/` programme (§6), not a flag. Inductor may also *lose* to the
  hand Triton kernels already in the step (`lowbit_mm`, `fp4_bwd`,
  `eightbit_triton`) — at tiny scale it measurably does (§3.2: 0.48–0.76×
  eager, breaks fragmenting the graph).
- **Plain statement:** the GPU tiny numbers already land compile far
  *below* graph-only, and §2's arithmetic caps its production headroom at
  ≈1.03–1.05× over graph. Compile's value in the new engine is therefore
  single-path simplicity (one mechanism, no capture-refusal matrix), not
  speed. The 2–3× claim should be retired: measured stack vs eager is
  1.44× today (≈1.5× with compile headroom), and the rest requires
  non-GEMM kernel fusion.

## 6. kernels/ pilot

`kernels/` at repo root (train/), skeleton only, nothing in `src/` imports it:

- `kernels/rmsnorm.py` — copy (not move) of the eager fallback
  `model/fused.py:173-187`; production path untouched.
- `kernels/README.md` — every current kernel file mapped to its `kernels/`
  target with its ENGINE-PRO budget line (`ENGINE-PRO.md:71-73`):
  `fused.py`→`norms.py`/`glu.py`, `lowbit_mm.py`→`lowbit_mm.py`,
  `fp4_bwd.py`→absorbed into `lowbit_mm.py`, `quant.py`→`quantise.py`,
  `eightbit_triton.py`→`adam8bit_bucket.py`, `paramtail_triton.py`→
  `clip_epilogue.py`, `packed.py`→absorbed into `quantise.py`. Table sums
  ≈3.4k LOC vs the 1,800 LOC budget: it fits only after the torch twins
  leave core (to `verify/`) and the three quantise variants merge into one.
- Parity (CPU, 2026-12-12): vs `fused.norm` (`set_fused(False)`), fp32/bf16 ×
  (4,64)/(2,3,128) — max rel err 0.0, `torch.equal` True ×4. GPU parity
  NOT MEASURED (no free window).

## 7. Integration plan (single-path rule)

**Engine core (one implementation per op, always compiled):**

- Step body = `torch.compile(..., dynamic=False)` over fwd+bwd+clip inside
  one outer `GraphStep` capture; optimizer step compiled as its own unit
  over preallocated state (§4 item 5). Measured constraint (§3.2):
  `mode="reduce-overhead"` inside an outer capture crashes capture
  (`cudaErrorStreamCaptureInvalidated`), so the composable form is
  outer-capture + inductor kernels without cudagraph trees — the
  `mode=default`+graph arm still needs its GPU measurement (queued,
  §3.2) before this bullet is settled; either way there is exactly one
  path. Mode is a build-time constant of the engine package, **not** a
  user config key — there is no `compile_mode` flag in core. (The
  existing runtime switch `torch_compile` at `config.py:576`/
  `trainer.py:344-347` is deleted on promotion, not extended.)
- Static-shape discipline: `dynamic=False`; all buffers (batch, codes,
  MoE capacity, counters, lr/clip scalars as device tensors per ENGINE-PRO
  R2) allocated at build; seq/batch fixed per run. Recompilation guard =
  construction, not config: any shape change is a new engine instance.
- `dx`/`both`: excluded from core until §4 item 4 is root-caused (§4).
- `kernels/` becomes the only kernel home per the §6 map, inside the
  1,800 LOC budget; each op has exactly one implementation there.

**External `verify/` harness (imports engine as a library; zero test hooks
in engine code):**

- `verify/ref/` — eager reference implementations (the current torch twins
  from `fused.py`, `quant.py`, etc., moved out of core on promotion);
  parity checks run engine-vs-ref on fixed tensors (rel ≤1e-6 for kernels).
- `verify/compile_smoke` — CPU tiny compile+parity run (the §3.1 pilot,
  runnable in `make check` at ~2 min) + GPU arm when a card is free;
  `TORCH_LOGS=recompiles` output asserted break-free for the core stack.
- `verify/sync_gate` — grep gate for host reads (`.item(`, `bool(tensor)`,
  `float(tensor)`, `.cpu(`, `synchronize`) over engine core (ENGINE-PRO
  R1, `ENGINE-PRO.md:86`); this gate is what would have caught
  `kda.py:288` before dynamo did.
- Lean specs / OpenSpec kernel specs per ENGINE-PRO §7.2 — unchanged,
  live outside the engine as today.

**`sandbox/` (outside engine packages, never imported by the trainer):**
dx-backward experiments, MoE fixed-buffer prototype, mode experiments
(`default` vs `reduce-overhead` on GPU). Promotion = replacement of the
core implementation in one change, with the verify/ parity suite re-run.

**CI gate idea:** `verify/compile_smoke` (CPU) in `make check`; GPU compile
arms nightly on the self-hosted runner when a card is free. A compile that
falls back to eager (recompile_limit, §4 item 2) must fail the gate loudly,
not pass silently.

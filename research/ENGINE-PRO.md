# ENGINE-PRO: zero-host-sync training engine architecture

2026-12-12. Design only; no src edits. Working tree `/home/sehaxe/dormouse2/train`
(`src/dormouse_train/`, 29,361 LOC total measured: model 14,739, optim+train 8,707,
config/cli 3,037, data 1,350, eval+posttrain+tools 1,153). Companion script:
`tools/sync_audit.py` (stdlib, CPU; 598 raw candidates, 69 in hot files; hand
classification below — the script over-matches `float(dict)` config reads).
No `MINIMAL-ENGINE*` audit exists in `research/` (checked), so LOC counts here are
my own. Citation base: `research/SPEED-100K.md` (clean reference: 25,340 tok/s,
step_s median 0.3233 s over 146,487 steps, peak 3.045 GiB, 191M params,
8,192 tok/step; eager profile: named GEMM ≈243 ms, named non-GEMM ≈141 ms of
802 ms self-CUDA, ≈12k launches/step eager; AdamW8Bit fusion 395→2 launches,
21.0→9.0 ms isolated ≈3.7% of step if exposed; EMA-off lever +1.7% median).

## 1. Sync census (measured, hand-classified)

### EVERY-STEP (production config: adamw8bit, graph on, EMA on, no SFT/keystore/slots)

| # | site | syncs/step | notes |
|---|---|---:|---|
| S1 | `train/graph.py:442` `_last_loss()=float(self.loss)`, called `:501` for nan_guard count | 1 blocking | after `graph.replay()` `:455`; host waits for whole GPU step |
| S2 | `train/graph.py:520-521` `float(self.loss)`, `float(self.norm)` in StepResult | 1 blocking + 1 redundant copy | loss re-read after S1 already synced |
| S3 | `optim/eightbit.py:759-760` `prepare()` blocking pinned→device coeff/seed copy (24 B) | 1 blocking copy/step | deliberate `:755-758`; before replay, µs-scale but serial |
| S4 | `data/bin.py:105-107` `np.stack` per-row slices + `.astype(np.int64)`, then `graph.py:453-454` `host_x.copy_(x)` CPU→pinned | 0 GPU sync, host-serial | warm read 0.2 ms vs cold 47 ms = 6.5% stall documented `data/bin.py:29-31`; prefetch (`trainer.py:580-582`, `bin.py:49-82`) only issues `POSIX_FADV_WILLNEED` for next step, batch assembly itself is still on the critical path, pageable→pinned copy |
| S5 | `journal.py:78-80` (dormouse_core sibling `../core/src/dormouse_core/journal.py`): `open("a")`+write+close per step, called `trainer.py:688` | 0 GPU sync, syscall/step | no fsync (good); `records` list grows unbounded in RAM `:80` |
| S6 | `trainer.py:656` `counters.check()` every step | 0 GPU sync | pure host dict scan (`counters.py:90-94`); cost = Python only, tens of µs ESTIMATE |

Eager path (`train/step.py`, graph off) adds: S1′ `bool(torch.isfinite(loss_sum) & grad_ok)` `:170` (1 blocking; per-param `isfinite().all()`s stack on device `:52-53`, one host read — the old per-param loop `:160-163` is bench-only `sync_checks`, never default `:85-86`); S2′ `float(loss_sum)` `:187` + `float(norm)` `:188` where `norm` is `clip_grad_norm_` return `:176` (2 blocking). Eager total ≈3 blocking syncs/step + ≈12k launches (SPEED-100K profile).

Production graph total: **2 blocking waits + 1 blocking 24 B copy + 1 host-serial batch build + 1 journal open/write/close per step**. The waits themselves are not bubbles (GPU is busy during them); the bubble is host work *between* replay end and next replay launch: batch build (S4) + journal (S5) + counters/EMA-launch Python (`trainer.py:638-656`). That gap is unmeasured — see §4.

### CONDITIONAL every-step (only with the arm on)

- SFT/masked: `float(masses.sum())` `step.py:106`, `float(masses[micro])` `:131`/micro, `int(mask.sum())` `:186` — 1+accum+1 syncs.
- Keystore: `trainer.py:674-679` `gate_stats()` (`.tolist()` `model/keystore.py:228`) + `float(last_gate_grad)` every step.
- Slots (slot_bits on): `int(hit.sum())` `model/slots.py:255` per write; snapshot guard `trainer.py:602` keeps it host-side otherwise.
- Offloaded AdamW8Bit arm: `torch.cuda.synchronize()` `eightbit.py:644` every step (not production; fused resident path is `:763ff`).
- PerParamClip fused path: **no sync** — GPU tables, `gradclip.py:91-97,130-145`; `_publish()` pointer compare `:148-170` is host metadata (`data_ptr`, no sync) + pinned `non_blocking` table copy `paramtail.py:137`. Loop path `:172-209` is CPU/acceptably GPU-tensor-only.
- EMA: fused, 1 kernel/dtype, no sync (`ema.py:107-109`); runs eager after replay (`trainer.py:638-639`) — launch gap only.
- Muon (not production): per-param Python loop `optim/muon.py:346-372`, polar chain launches; scalars are host floats from param groups — no tensor sync, but ~100s of launches and not graph-capturable.

### EVERY-EVAL / BOUNDARY-ONLY (correct today, keep)

- `alpha_clamped(model)` device flag OR-reduced `model/clamp.py:14-30`, read `bool(...)` only at eval `trainer.py:823-825` — the exemplar pattern.
- Eval cadence `trainer.py:777` (`eval_every`, default production 200): `heldout_loss` ×1 (+×1 for EMA copy eval `:812-822`, full state clone/swap — boundary cost, ~2× eval), gate check `:768-776` (`gate.py:45` per-param `.item()` ×params — eval only, acceptable).
- Checkpoint `trainer.py:934-935` (`ckpt_every`): `os.fsync` file+dir `train/checkpoint.py:82-85`, CPU-mapped load — boundary.
- Counters in model forward: ~82 `counters.count(...)` sites, all shape-derived host ints (e.g. `kda.py:310`, `moe.py:150`) — no sync; inside graph capture they are skipped and replaced by per-replay constants (`graph.py:294-295,459-518`). `Counters` itself is a host `dict[Counter]` (`dormouse_core/counters.py:52-62`); `check()` cadence is every step but free of GPU sync.
- RNG: data windows from NumPy `default_rng([seed,step])` on host (`bin.py:46,103`) — CPU compute, no GPU sync, but per-step Python. GPU-side `torch.randint` stays on device (`tape.py:207`); `ivf.py:68,74` `int(torch.randint(...))` syncs but is off the pretrain hot path. Loop-depth sampling: `loop_passes` is a host config int (`model.py:96`), reset at eval (`trainer.py:774,791`); entropy-cascade `float()` reads (`loops.py:214,357,373,377,387,404`) exist only in arms the graph refuses (`graph.py:133-164`, incl. fp4-dx segfault refusal `:165-174`).
- Decode (`model/decode.py`): argmax stays on device `:415,466,730`; `.cpu().numpy()` only at prefill `:702`; `synchronize()` only in `capture()` `:756,762,770` — boundary. Host stop-check per generated token is serve-side and unverified here (§5).

## 2. Architecture (target ≤6,800 src LOC vs 29,361 today; single-path recount in §8)

Hard rule for every module: the training step is a pure tensor composition.
Python control flow may branch on *shapes and config* (static), never on *values*.
Binding overlay (§8): every op has exactly ONE implementation, always active;
all references/tests/benchmarks live in `verify/`, all experiments in `sandbox/`.

### `core/` — 900 LOC
Config (one dataclass tree, zero dead fields: a field with no reader fails lint), errors (`LoudError/MissingReport` as today), registry (mechanism→counter binding, one mechanism per counter, `counters.py:64-83` discipline kept), counters, journal.
Interface: `Counters.count(key, n:int|Tensor)`, `.check()`, `.snapshot()->dict` (host read = boundary only); `Journal.enqueue(record)->None`, `.flush()->None` (boundary).
NEVER: open the journal file per record (one fd, buffered, flush every N steps or at boundaries); NEVER grow an unbounded in-RAM record list (bounded ring, spill counter).

### `data/` — 650 LOC
Memmap token bins (`bin.py:27` kept), prefetch pipeline: pinned double buffers, background thread fills buffer k+1 while step k runs; window starts prebuilt per epoch as one GPU int32 index tensor; batch assembly = `index_select` from a pinned staging copy (zero per-token Python).
Interface: `next_batch(step)->(x_gpu, y_gpu)` (already on device, non_blocking copy issued ≥1 step ahead); `prefetch_depth>=2`.
NEVER: `np.stack` of per-row slices on the step path; NEVER pageable→pinned copy inside the step; NEVER draw RNG inside the step (starts are a pure function of `(seed,step)`, precomputed).

### `model/` — 2,400 LOC
Block primitives as pure functions over tensors. ONE attention protocol for all kinds (KDA/GQA/CSA/HCA):
`attn(x, state, counters_gpu) -> (out, state')` — same signature, state is an explicit tensor bundle (KDA `S/conv`, GQA `k/v` as in decode `_GQAState` pattern `decode.py:714-719`), no hidden Python state read mid-step. ONE FFN protocol (dense/TSCT/MoE/delta): `ffn(x, counters_gpu) -> out`. Quantization is a dtype policy at projection boundaries only (ternary/int4/fp4 in/out dtypes), never a Python branch on values.
NEVER: `.item()/float()/bool()` on tensors inside forward; NEVER data-dependent shapes (MoD/MoR/cascade are NOT engine paths — `sandbox/` experiments until promoted by replacement, §8; engine refuses them at load as `graph.py:133-164` does today); NEVER host-side counter reads (increments are GPU `add_` on an int32 tensor, §3 R3 — today they are host dict bumps, shape-derived, which is why capture must skip them).

### `kernel/` — 1,300 LOC
Current fused kernels keep their signatures as the contract: `quantise`, `scaled_mm` (fwd/dx/dw as `lowbit_mm.py`), `fp4_bwd.quantise_pair`, norms/clip/EMA epilogues (`paramtail_triton.py`, `eightbit_triton.py:143-202` batched update) — exactly one implementation per op in the engine; the pure-Python references live in `verify/references/` (§8), never beside the kernel, and parity is v3 compare style (fixed inputs, bitwise or stated-tolerance compare, counter fires per call).
NEVER: a kernel that needs a host scalar not passed as a tensor argument (clip threshold, lr, decay, step-k all arrive as device tensors — the `eightbit.py:736-760` coeff-table pattern generalized); NEVER per-parameter Python launch loops in the step (one launch per dtype/group bucket).

### `train/` — 1,100 LOC
Step as composition: `step(x,y) = tier2_optimizer_step(clip(ema_guard(backward(forward(x,y))))` — the compiled (captured-graph) step is THE step, end-to-end (the `graph.py:291-340` body, which already does arithmetic NaN scrub `:324-333` instead of branching); there is no eager step variant in the engine (eager reference lives in `verify/`), and exactly one optimizer implementation (the Tier-2 economy optimizer, fused-bucket AdamW8Bit form today; Muon polar chain is a `sandbox/` experiment until it replaces it via an OpenSpec change, §8). Clip inside the optimizer kernel (global norm computed on device, factor applied on device; threshold is a tensor). PerParamClip + EMA stay as fused descriptor-table kernels (`gradclip.py`, `ema.py` — already zero-sync, keep). Counters accumulate on GPU; journal fills from a pinned staging ring filled by async copy every N steps.
Boundary-only operations, listed exhaustively: eval, checkpoint, capture, `counters.check()` host read, journal flush.
NEVER: Python branch on loss/norm/finite inside the step; NEVER `float()` results into the trainer except at the journal-flush boundary (batched: one D2H copy of a small `[loss,norm,counters...]` staging tensor every N steps).

### `serve/` — 450 LOC
Decode session with persistent state pools (one bundle per attention kind, preallocated), prefix-cache hooks at block boundaries, one graph-captured decode step (`decode.py:747-770` capture kept; argmax on device `:415`). Prefill `.cpu()` boundary `:702` kept. Sampling RNG on device with per-token offset tensor; host reads a token only when the caller asks (streaming) — stop-condition checks are the caller's boundary, stated in the API.
NEVER: host sync per token on the batched path; NEVER state reallocation mid-session (shape changes = new session).

## 3. Zero-sync rules (enforceable)

- **R1** Banned patterns in `train/`, `model/` hot files and `kernel/` launchers: `.item(`, `.cpu(`, `.tolist(`, `float(<tensor-expr>)`, `bool(<tensor-expr>)`, `torch.cuda.synchronize`, `stream.synchronize`. Gate: `tools/sync_audit.py --gate` in CI over an allowlist of boundary files (eval/checkpoint/capture modules listed explicitly). Design only here; do not wire until Phase 1 lands.
- **R2** Every scalar a kernel consumes is a device tensor end-to-end: lr, clip threshold, decays, step index, NaN mask. Host writes them into pinned staging *before* the step (one 24 B-style copy, async, double-buffered so `eightbit.py:755-760`'s blocking copy disappears).
- **R3** Counters are one GPU int64 tensor; kernels/`add_` increment on device. Host reads the whole tensor (`snapshot`) only at eval/checkpoint/journal-flush boundaries: cost = 1 D2H copy of ≤8 KB + `check()` on host ints. `enable/check` discipline unchanged (one mechanism per counter).
- **R4** Data pipeline depth ≥2 pinned batches in flight; window indices prebuilt per epoch on GPU; step path performs at most one `non_blocking` copy issue.
- **R5** Journal: one fd opened at run start, records staged in a pinned ring, flushed by a background thread every N=50 steps (ESTIMATE: ≤10 ms OS time per flush, off critical path); fsync only at checkpoint/end. Loss of ≤50 records on kill is the stated trade (checkpoint already bounds loss to `ckpt_every`).
- **R6** All RNG on device (Philox/counter-based) with a per-step offset *tensor*; host never draws in the step. Data-window RNG stays host-side but precomputed per epoch (R4), which is not in the step.
- **R7** Structural variation (loop passes, expert routing shape, cascade windows) only at recapture boundaries. Mid-step shapes are static; value-dependent mechanisms are not engine paths at all (sandbox only, §8) and are refused at load (current `graph.py:125-174` refusal list is the template, minus its runtime-variant framing). R8/R9 (single-path + external verification) are defined in §8.

## 4. Gains estimate (labelled ESTIMATE unless cited MEASURED)

Basis: clean step 323.3 ms @8,192 tok (25,340 tok/s, MEASURED). Removing syncs does not remove GPU work; it removes the host gap between steps. Under graph capture that gap = S4 batch build (warm ≈0.2 ms page-in + unmeasured `np.stack`/astype/copy) + S5 journal open/write/close + Python loop overhead (`trainer.py:602-688`, incl. EMA/clip launches and `counters.check()`). None of these were timed separately in any journal (step_s is wall of the whole loop body, `trainer.py:573,661`).

- Graph mode, zero-sync total: **+0.5–3% ESTIMATE** (host gap 2–10 ms of 323 ms). Plainly: **<5%**. The two prior fusions confirm the scale — Adam 395→2 launches ≈3.7% isolated if fully exposed (MEASURED, SPEED-100K), clip+EMA fusion ≈+2.3% under graph (prior fact); both were launch-count reductions, and remaining sync sites S1–S3 are single µs–ms copies whose waits overlap GPU work.
- Historical eager step (today's code, not an engine mode under §8): **+5–15% ESTIMATE** from deleting it — 3 blocking syncs + ~12k launches/step serialise host and GPU (graph vs eager clean: 25,340 vs ~11.7k tok/s non-profiled eager in SPEED-100K — MEASURED, different arms).
- 191M projection (graph, zero-sync): 25,340 × 1.005–1.03 ≈ **25.5k–26.1k tok/s ESTIMATE**. The 55%-non-GEMM wall (MEASURED profile shares) is kernel work, untouched by this design; 100k remains unreachable (SPEED-100K ceiling arithmetic).
- 600M projection: same-MFU scaling, ESTIMATE only — useful throughput at 191M = 25,340×191.35M×6 ≈ 29.1 TFLOP/s; at equal MFU, 600M tok/s ≈ 29.1e12/(6×600e6) ≈ **8.1k tok/s ESTIMATE** (±MFU drift; no 600M journal exists to verify).
- VRAM: unchanged claim holds. New state is O(KB) counters + 2 pinned batches (≈2×128 KB at production shape) + journal ring (RAM, bounded); graph pools and kernel workspaces are reused, not added. Dense-fallback additions in SPEED-100K moved peak 2.98→3.43 GiB — that was kernel workspace, already counted in today's 3.045 GiB clean peak.

Unverified: host gap per component (needs a `perf_counter` breakdown around S4/S5/S6 in the trainer — one-line instrumentation, Phase 0); SFT/keystore conditional sync costs; serve-side per-token host reads.

## 5. Migration order

| phase | files touched | gate | rollback |
|---|---|---|---|
| 0 census (this doc + `tools/sync_audit.py`) — openspec change `engine-pro-census` first (§7.1) | research/, tools/, openspec/ only | script runs clean on CPU; counts above reproduced; `openspec validate --strict` green | delete both files + change dir |
| 1 counters/clip/journal async (openspec change `zero-sync-step` first, §7.1): GPU counter tensor (R3), clip threshold as tensor (R2), journal ring+thread (R5), drop duplicate `float(self.loss)` read S2 | `train/step.py`, `train/graph.py`, `train/trainer.py`, core counters/journal | parity: 200-step paired run Δloss ≤0.02 & counters identical at eval reads; `--gate` census shows S1/S2 gone from hot files | `git revert` of the change commit (no runtime flag, §8) |
| 2 data prefetch pinned (openspec change `pinned-data-pipeline` first): double-buffer pinned staging, prebuilt GPU indices, remove `np.stack` from step path (R4) | `data/bin.py`, `train/trainer.py` batch site, `train/graph.py` host buffers | batch-identity test: same `(seed,step)` windows bitwise; warm-step host-gap timer <1 ms | `git revert` of the change commit |
| 3 kernel epilogue fusions (openspec changes `fused-clip-epilogue`, `kda-chunk-spec` first, §7.2 Lean mirrors L1–L5): global-norm clip in the Tier-2 optimizer bucket kernel (R2); Muon remains a `sandbox/` experiment, not an engine path (§8) | `optim/eightbit_triton.py`, `kernel/` refs, parity harness | v3-style compare (`verify/parity/`): fused vs reference bitwise on fixed shapes incl. ragged; graph replay test passes; dx-under-graph refusal kept (`graph.py:165-174`) | `git revert` of the change commit (old kernel deleted in the same change that replaces it) |
| 4 module split + dead-code deletion to ≤6,800 LOC src (openspec change `engine-module-split` first, one capability per module §7.1) | whole tree | full test suite + conventions test (one public class/module) + import-boundary test (§8 R9); 200-step tok/s within noise of Phase-3 baseline | `git revert` per module change; moved experiments land in `sandbox/` in the same commit |

Shared/dedupe items with any future MINIMAL-ENGINE audit (avoid double deletion):
Under §8 these are not deletions-to-fit-a-budget but moves: everything not on the single production path goes to `sandbox/` (not imported, not shipped) in the same change that removes it from the engine — dead optimizers (`adana.py` 208, `galore.py` 261, `flip.py` 279, `factored.py` 251, `gradquant.py`, `int8master.py`, `ternarymaster.py`, plus Muon polar `muon.py` 399 as an experiment), StepJEPA×2 (`step_jepa.py` 210 + `step_jepa2.py` 601), experimental model modules (`coded_facts.py` 548, `keystore.py` 888, `selfcost.py` 355), `train/selfmod.py` 529/`steering.py`/`spectral.py` if outside the production recipe, and the second serve path (`generate.py` vs `decode.py` — one decode session survives). Each move needs a config-reachability grep first; promotion back = replace-in-place via its own OpenSpec change (§8), never a re-added parallel path.

## 6. Unverified items

1. Host-gap breakdown (S4/S5/S6 ms) — no timer exists; Phase 0 must add one before Phase 1 sizing is trusted.
2. Whether `prepare()`'s blocking copy (S3) sits inside or outside the single compiled step's replay in the target composition — code says outside capture today (`eightbit.py:774-775`), not measured; under §8 there is one step form to measure it in.
3. Serve-path host reads per token in `model/generate.py` / `tools/serve_openai.py` — not audited (decode core is clean, §1).
4. `selfcost.summary()` (`trainer.py:682`) and `slots.write` host behaviour when those arms are on.
5. Journal flush cost at N=50 and record-loss bound under kill -9 — design bound, unmeasured.
6. 600M tok/s — formula only, no journal.

## 7. Governance + verification layer (OpenSpec + Lean + CI/CD)

Added by owner amendment. The zero-sync design above (§§1–6) is unchanged; this
layer governs how every change to it is proposed, proved, and merged. Tooling
LOC lives outside `src/`: OpenSpec specs are markdown (0 src lines), Lean is a
specification layer (0 runtime cost, not imported by the engine), CI glue under
`tools/` adds ≈600 lines and the `verify/` harness ≈2,500 lines (§8), both
counted separately from the 6,800-line src budget; `sandbox/` is not counted
(not shipped, not imported).

### 7.1 OpenSpec as the change protocol

Current state (verified): `openspec/config.yaml:1-19` is already tailored —
`schema: spec-driven`, context requires default-off flags + `MissingReport`-armed
counters (the §2 counter discipline is already spec law), proposal rules require
measured numbers, flag/counter names, files touched, rollback, NOT-YET-MEASURED
honesty; tasks rule is "flag + counter first, mechanism second, tests third,
A/B gate last". Layout is the standard one: 4 active changes
(`loop-input-injection`, `pyramid-ivf`, `step-jepa-segments`, `tape-content-read`),
each with `proposal.md`/`design.md`/`tasks.md`/`specs/<capability>/spec.md` and a
`.openspec.yaml` (`schema: spec-driven`, `created:` date). `openspec/specs/` holds
only `.gitkeep` and `openspec/changes/archive/` is empty — no change has been
archived yet, so archive rules below are new by design, not by precedent.

Carries over unchanged: schema, directory layout, proposal/tasks rules in
`config.yaml`, SHALL/WHEN/THEN scenario format in spec deltas, one capability per
change. Changes: (a) `config.yaml` gains two rules — every kernel capability spec
MUST name its Lean statement id and runtime mirror test (§7.2), and every train/
capability spec MUST state its sync class (EVERY-STEP/EVERY-EVAL/BOUNDARY per §1)
with the R1 gate as evidence; (b) `specs/` gets populated by archiving (below);
(c) `wt-v3/openspec/` precedent is adopted for kernel work: one change per kernel
(`ternary-quant-kernel`, `rmsnorm-kernel`, `masked-softmax-kernel`,
`kda-recurrence-kernel` exist there as the template; their `config.yaml` is the
stock template, so train's tailored config stays canonical).

Module → capability map (one spec capability per module seam):

| module (§2) | OpenSpec capability | headline requirements |
|---|---|---|
| `core/` | `engine-core` | config zero-dead-fields; counter enable/check discipline; journal envelope + flush contract (R5) |
| `data/` | `token-pipeline` | batch identity `(seed,step)`; pinned depth ≥2 (R4); no per-token Python |
| `model/` | `attention-protocol`, `ffn-protocol` | one signature per kind; static shapes in step (R7); quantization at boundaries only |
| `kernel/` | `ternary-quant`, `rmsnorm`, `masked-softmax`, `kda-recurrence`, `lowbit-mm`, `adam8bit-bucket`, `clip-epilogue` | per-kernel: Lean statement id (§7.2), reference impl, tolerance line (wt-v3 `compare/run.py` refuses without `TOLERANCE:`) |
| `train/` | `zero-sync-step`, `eval-boundary`, `checkpoint-boundary` | R1–R7; boundary syncs listed exhaustively; counters host-read only at boundaries (R3) |
| `serve/` | `decode-session` | persistent state pools; device argmax; prefill boundary only |

Archive rules (new): a change archives (`openspec/changes/archive/<date>-<name>/`,
deltas merged into `openspec/specs/<capability>/spec.md`) only when all of:
(1) tasks all done with evidence commands+output pasted; (2) the plan-workflow
2-debugger gate passed — 1 implementer + 2 debuggers with distinct written angles
(e.g. debugger A: numeric parity vs reference; debugger B: sync-class/counter
audit), recorded in the change dir (never the implementer's own word);
(3) `openspec validate --all --strict` green; (4) Lean gate (§7.2) green for any
kernel capability touched. Unarchived changes never merge spec deltas by hand.

### 7.2 Lean formal layer

Precedent (verified): `../wt-v3/v3/lean/V3.lean` (106 lines, 11 theorems,
`import Std`, no `sorry` in file) proves today: ternary `clamp_idem` `:9-11`,
`nearestEven_int` `:24-26`, `code_int`/`code_idem` `:30-35` (round∘clamp is
idempotent), `dequant_zero_scale` `:39-40`; masked softmax only
`maskedSum_all_false` `:48-52` + `all_masked_undefined` `:56-60` (all-masked ⇒
denominator undefined); RMSNorm only scalar `rms_zero` `:68-70` given an assumed
denominator `s` (no bound, no `s` definition); KDA only linearity
`hom_add`/`step_add` `:86-97` (no boundedness, no chunk≡sequential). Axiom audit
mechanism: trailing `#print axioms` lines `:101-106` per theorem. Gate order in
`../wt-v3/v3/check.sh:10-23`: (1) `openspec validate --all --strict`, (2) `lake
build`, (3) Python reference unittests, (4) `compare/run.py all` kernel-vs-reference.
Gap in that script: it never greps build output for `sorryAx` — the `#print axioms`
output is printed but not asserted. Target CI adds one step:
`lake build 2>&1 | tee lean.log; ! grep -q sorryAx lean.log` (plus `grep sorry`
over `lean/` sources). Lake project: `lakefile.toml` (name v3, one lib `V3`), no
`lean-toolchain` file present in wt-v3 — CI must pin the toolchain explicitly
(Mathlib-free `Std`-only proofs keep builds to seconds; pin via `lean-toolchain`).

Proof extension list (statement → runtime mirror; both gates required — Lean
proves the spec, numeric tests prove the kernel matches the spec):

| id | statement sketch | proves | runtime mirror | difficulty |
|---|---|---|---|---|
| L1 causal mask | masked softmax: for mask `j≤i`, output at `i` is a function of scores `≤i` only (`maskedSum` with future entries dropped = full sum) | extends `maskedSum_all_false` | prefix-invariance test: perturbing future tokens changes no past logits (exact) | 2–3 d |
| L2 softmax | defined iff ≥1 unmasked; probs ≥0, sum to 1 | `all_masked_undefined` + partition lemmas | property test: random logits, sum=1±1e-6, all-masked row is NaN/refused per spec | 2–4 d |
| L3 RMSNorm bound | with `s²=mean(x²)+eps`, `eps>0`: ∀i, |rmsRow xᵢ| ≤ wᵢ·√n (needs ℝ sqrt or ℚ hypothesis `s²=…` — formalize over ℝ) | `rms_zero` is the seed | reference test `test_rmsnorm.py` (exists in wt-v3) + bound assert on random rows | 3–5 d |
| L4 ternary error | nearest-even round-to-nearest + clamp: \|s·code(x/s)−x\| ≤ s/2 when unsaturated, ≤ stated saturation bound else | builds on `code_idem`/`nearestEven_int` | `test_ternary.py` + error-bound sweep over scales/shapes | 3–6 d |
| L5 KDA invariants | (a) chunk-parallel step ≡ sequential fold (associativity of `step` composition, from `step_add`); (b) boundedness: \|a\|≤1 ⇒ ‖Sₜ‖ ≤ Σ\|a\|ᵏ‖k·v‖ geometric bound | new; hardest | chunk-vs-recurrent parity test (existing KDA tests) + state-norm bound assert | 5–10 d |

Total new proof effort ≈15–28 agent-days across 5 statements; L1+L2 first (they
gate the attention protocol), L5 last (gates `kda-recurrence` capability only —
engine work does not block on it). Std-only keeps `lake build` CPU-cheap (<1 min
target; unverified in this tree — MEASURED only that wt-v3 builds as one 106-line
file).

### 7.3 CI/CD (AnomalyCo-style, itemized from repo records)

`research/PRACTICES-VERDICT.md` (83 lines) is the repo's own record: 7 failure
classes, "5 closed by code+process, PR still building" `:76-80` — the workflows
below are that PR process, and `triage.yml:3` explicitly names the AnomalyCo
precedent ("Anomaly closes AI-slop pull requests with a machine"). Current state
per gate (all verified in `.github/workflows/`):

| stage | exists today (file) | exact command | gap | cost to add |
|---|---|---|---|---|
| fast lint/format/types | `check.yml` (push+PR, 20 min): ruff check+format, mypy src; `Makefile:check` mirrors | `uv run ruff check .`, `ruff format --check .`, `mypy src` | target <2 min on PR path: `pr-fast.yml` runs affected tests only, but lint/types still run full in `check.yml` — split a ≤2 min `fast` job (lint+format+types+ratchets, no pytest) | 2 ah |
| ratchets / anti-slop | `tools/file-size.sh` (660-line ratchet `:34`), `tools/anti_slop.py` bans `.item()`+`data_ptr` AST-wide with per-line allowlist (6 entries, all `eightbit_triton.py:269-274`) | `bash tools/file-size.sh && python tools/anti_slop.py` | anti_slop covers only 2 patterns; R1 needs `float()/bool()` on tensors, `.cpu()/.tolist()`, `synchronize` — extend AST rules + allowlist entries for boundary files | 4 ah |
| sync-grep gate (R1+R8, §8) | none as CI step (`tools/sync_audit.py` is census-only; `tools/anti_slop.py` bans 2 patterns) | `python verify/sync_gate.py` (AST bans: `.item()`, tensor `float()/bool()`, `.cpu()/.tolist()`, `synchronize`, alternate-path flags, env switches — engine src only) | wire into `check.yml` as a `verify/` stage (§8); allowlist per line with reason, as anti_slop does today | 4 ah |
| import-boundary gate (R9) | none | `python verify/import_boundary_test.py` | new test: engine packages import nothing from `verify/`, `sandbox/`, `research/`; `verify/` may import engine (design §8) | 3 ah |
| OpenSpec validate | none in train CI (wt-v3 `check.sh:11-12` has it) | `bunx --bun @fission-ai/openspec validate --all --strict --no-interactive` | add job/step; needs bun or npm openspec install (pin version) | 3 ah |
| Lean build + no-sorryAx | none (wt-v3 `check.sh:14-16` only) | `cd lean && lake build 2>&1 \| tee /tmp/lean.log; ! grep -q sorryAx /tmp/lean.log` | new `lean/` dir in train (port V3.lean 106 lines), pin toolchain, elan cache in CI | 6 ah |
| unit + parity tests | `check.yml`: full pytest `--cov` (fail_under=80, `pyproject.toml:106`); `pr-fast.yml`: affected-only (module→test grep map); wt-v3 compare harness pattern exists outside tree | `uv run python -m pytest -q`, `--cov-fail-under=…` | (a) coverage floor split: config 80 vs nightly CLI 93 — unify at 93 in config once Phase 4 deletions land (80 until then, stated); (b) port kernel-vs-reference compare (tolerance from spec delta) into `tests/` | 8 ah |
| GPU smoke | `check.yml` gpu job: self-hosted `[self-hosted, gpu]`, gated `vars.GPU_RUNNER_ONLINE=='true'`, never blocks PR (no card in standard CI) | `uv run python -m pytest tests -m gpu` | by design card-bound: keep nightly/on-merge-via-self-hosted, NOT per-PR; add nightly GPU job reusing same gate + node marker file per AGENTS.md | 4 ah |
| nightly full | `nightly.yml` cron 02:00 UTC: full suite `--cov-fail-under=93`, `make regression`, auto-issue on red | `make regression` | **BUG: no `regression` target in `Makefile`** (verified: targets are install/check/test/smoke/repro) — nightly step fails today; restore target (200-step seeded band) | 3 ah |
| security / secrets | `security.yml`: CodeQL weekly+push-main; secret-shape grep; `/home/sehaxe` absolute-path grep. `deps.yml`: dependency-review fail-on-high + `uv lock --check` on manifest PRs | greps inline in workflow | none structural; add `gitleaks`-style history scan only if history grows — not now | 0 |
| build wheel + smoke install | `release.yml` on tag `v*`: full pytest → `uv build` → clean-venv install + import smoke → GitHub release | `uv build`, pip install dist/*.whl in venv | publish SHA256 hashes of artifacts in release notes (`sha256sum dist/*` step) — dorm-runtime precedent: scripted tag via `tools/tag-release.sh` | 2 ah |
| PR template + triage | `.github/pull_request_template.md`: What/Why/Evidence(`command:`/`output:`)/Gates incl. ≤660 lines, journal+counter evidence, no-test-weakening. `triage.yml`: AnomalyCo-style machine gate (body ≥120 chars, Evidence+What sections, >200-line source diff without tests flagged) | — | template gains two checkboxes: OpenSpec change id + Lean statement id when kernel/train touched | 1 ah |
| CODEOWNERS / branch protection | **absent**: no `CODEOWNERS` file; required-checks/protection rules not visible from repo (GitHub settings, unverified) | — | add `.github/CODEOWNERS` by module (`kernel/`, `lean/`, `openspec/specs/` → owner; `train/` step → owner); set required checks = fast-lint, check, openspec-validate, lean, sync-gate (branch-protection change is owner action in GitHub UI, not a file) | 2 ah + owner UI |
| Pages/deploy | none (no pages workflow) | — | N/A unless docs site is wanted; spec docs already live in `openspec/` in-repo | 0 |

Target pipeline (per PR): `pr-fast` (affected tests) + `fast` (lint/format/types/
ratchets/openspec-validate/lean/import-boundary, ≤2 min goal) in parallel →
`verify` stage (`verify/run_all.sh`: sync-gate, kernel parity vs `verify/references/`,
bench smoke — §8) → `check` (full CPU suite+coverage+repro) → merge (2-debugger
gate recorded, §7.1).
Nightly: full suite + regression band + GPU smoke on self-hosted when
`GPU_RUNNER_ONLINE=true` + coverage floor. Release: tag → tests → build → smoke
install → artifacts + SHA256 → GitHub release. Total add cost ≈40 agent-hours
(≈4–5 days), of which Lean proofs themselves are 15–28 d (§7.2) and CI plumbing
is the remainder; src budget is 6,800 after the §8 recount (§2), `tools/` grows
≈600 lines and `verify/` ≈2,500 lines, both outside `src/`.

## 8. Single-path rule + external verification (binding overlay)

Added by owner amendment; supersedes every flag/fallback/variant mention above
where they conflict. The zero-sync rules R1–R7 and the OpenSpec/Lean/CI layer
(§7) stand; this section removes the alternate paths they previously tolerated.

### 8.1 R8 — one implementation per op, always active

Every function in the engine has exactly one implementation, compiled form is
the execution mode (no eager-vs-compiled switch in `core/`/`train/`), the
Tier-2 economy optimizer is the optimizer (no resident-vs-offload switch, no
second optimizer kind in the engine), and each attention kind has one
implementation selected by the layer pattern at build time — kinds differ by
pattern, never by a runtime flag. Concretely deleted-or-moved today:
AdamW8Bit's per-parameter/offloaded arms (`eightbit.py` triples → fused bucket
only in `kernel/`), the eager `train_step` as an engine path (compiled step is
the step; eager survives only as a `verify/` reference), Muon polar chain,
StepJEPA×2, the second serve path, and every `*_mode`/`if cfg.…` duplicate of
the same op.

- **R8 (enforceable):** banned in engine `src/` — alternate-path mode strings
  (`*_mode\s*=\s*.*"(eager|fallback|legacy|offload|resident|shadow)"` and the
  `if …mode ==`/`getattr(…, "<x>_mode")` forms), env-var switches
  (`os.environ.get`/`getenv` outside the one startup device-selection boundary,
  allowlisted per line), and debug/verify branches (`if DEBUG`, `if verify`).
  Gate: `verify/sync_gate.py` AST+regex scan (§7.3), same per-line allowlist
  discipline as `tools/anti_slop.py` today.
- Promotion rule: an experiment in `sandbox/` becomes engine behavior only by
  *replacing* the engine implementation inside its own OpenSpec change; the old
  implementation is deleted in that same change. No graveyard flags, no
  parallel paths, ever. Layer-kind selection (KDA vs GQA per layer) is build-
  time pattern composition, not a per-op runtime branch.

### 8.2 R9 — external verification harness, zero hooks in the engine

All checking lives outside the engine packages so the base stays clean:

```
verify/                      # never imported by engine; not shipped in the wheel
  references/                # pure Python/torch eager references (rmsnorm, ternary,
                             # masked softmax, KDA fold, lowbit-mm dense ref, optimizer ref)
  parity/                    # v3-compare-style runners: tolerance read from the
                             # OpenSpec spec delta, refuse without TOLERANCE:
  lean_check.sh              # lake build + ! grep sorryAx (invokes top-level lean/)
  sync_gate.py               # R1 + R8 AST/regex gate over engine src
  openspec_gate.sh           # openspec validate --all --strict
  bench/                     # benchmark rigs (step timing breakdown for §4 gap)
  import_boundary_test.py    # R9 seam proof, run by CI
  run_all.sh                 # CI entry: sync → boundary → openspec → lean → parity → bench
sandbox/                     # experiments/prototypes: top-level, NOT imported by
                             # engine packages, not shipped; promotion per §8.1
```

- **R9 (enforceable):** engine code contains zero test hooks, debug branches,
  env-var switches, or `if verify:` paths (R8 patterns), and imports nothing
  from `verify/`, `sandbox/`, or `research/`. The import-boundary test
  (`verify/import_boundary_test.py`, import-linter style: walk engine imports,
  assert no forbidden prefixes; design only, CI-run) is the seam proof.
  `verify/` may import the engine freely — the dependency arrow is one-way.
- CI runs `verify/run_all.sh` as its own stage (§7.3); a red verify stage blocks
  merge exactly like a red test stage. Parity before/after every migration phase
  is measured by running `verify/parity/` against the pre-change tree (baseline)
  and the post-change tree — the replacement must match the reference the old
  path matched, or the OpenSpec delta tolerance must be re-justified in the change.

### 8.3 Revised budgets (single-path recount)

Removing per-op duplicates (references move to `verify/`, experiments to
`sandbox/` — neither counts against `src/`):

| module | was | now | main removals |
|---|---:|---:|---|
| `core/` | 1,100 | **900** | one counters form (GPU tensor), one journal form |
| `data/` | 800 | **650** | one pipeline (pinned); synchronous memmap path → sandbox |
| `model/` | 3,800 | **2,400** | StepJEPA×2, keystore/coded_facts/selfcost/slots experiments out; one impl per attn/FFN kind |
| `kernel/` | 1,800 | **1,300** | Adam triples → fused bucket only; Python refs → `verify/references/` |
| `train/` | 1,700 | **1,100** | eager step + graph variants → single compiled step; one optimizer |
| `serve/` | 800 | **450** | one decode session (second serve path → sandbox) |
| **total src** | **10,000** | **6,800** | −32% from dedupe alone |
| `verify/` (outside src) | — | ≈2,500 | references + parity + gates + bench |
| `sandbox/` | — | uncounted | not shipped, not imported |

### 8.4 Migration under single-path

Each phase (§5) is now: OpenSpec change → implement replacement in place →
`verify/` parity gate before/after → delete the old implementation in the same
change → archive after the 2-debugger gate (§7.1). Rollback is `git revert` of
that single change commit — clean precisely because there is no runtime flag
holding the old path open. Phase 4's "move to sandbox" commits delete from the
engine in the same commit they land in `sandbox/`; a sandbox experiment that is
never promoted simply stays unshipped.

## Phase1-implementation (2026-12-12, this tree, uncommitted)

Sync census after: production graph path 2 blocking waits + 1 blocking copy
-> 0 per step. Host reads remain only at eval boundaries (`eval_every`, plus
final step): one stacked D2H per boundary.

1. Loss tensor, boundary read. `StepResult.loss/grad_norm` are 0-d device
   tensors (`train/step.py`); `train/graph.py:456` `boundary_values()` is the
   only host read of the captured scalars (one stacked `tolist()`), called by
   the trainer at boundaries (`trainer.py:710`). `float(self.loss)` S1/S2 and
   `_last_loss` deleted. Graph `nan_guard`: the captured body increments a
   cumulative device counter (`graph.py:335`, loss-finite only, as before);
   the boundary read returns its delta and the trainer counts it. Eager
   `train_step` now uses the same arithmetic scrub as the graph
   (`nan_to_num_` + multiply by the device finite mask, decided before the
   scrub): a non-finite step steps on zero gradients (moments decay) instead
   of the old host-branch skip. Finite steps are bitwise unchanged; the
   semantics change is pinned by the rewritten
   `test_a_non_finite_loss_is_scrubbed_on_device_without_poisoning`
   (`tests/test_step.py`). `bad_steps` (per-step device tensor) carries the
   eager bad total to the same boundary. `nan_check` still counts every step
   on the host in both paths. Remaining eager host reads are the documented
   bench arm `sync_checks` and the SFT-mask conditionals, unchanged.
2. Eightbit coefficients (`optim/eightbit.py:719,739`): buffers allocated
   once in `_scalars` (rebuilt only on param-group-count change, bucket cache
   dropped then). The per-step pinned blocking copy is gone: values are
   computed on device in float64 from a scalar-fill step index
   (`_k64.fill_`) and host hyper-parameters as launch immediates; the seed is
   a scalar fill. CPU coefficients are bitwise the old host-computed ones
   (parity script below); CUDA double `pow` can differ by an ulp before the
   fp32 rounding.
3. Journal lifetime. Core gains an additive buffered mode
   (`core/src/dormouse_core/journal.py:102` `begin(flush_every=50)`,
   `flush()`, `close()`, context-manager protocol); the default per-record
   open/write/close path is unchanged for every other caller. The trainer
   begins after restore (`trainer.py:332`), wraps the run body in
   try/finally close, flushes every 50 records, before each checkpoint save
   (`:1001`) and the stop save (`:534`). A kill can lose at most the records
   since the last flush (<=50); the checkpoint cadence bounds re-training
   far above that. Step records carry `loss`/`grad_norm` only at eval
   boundaries (`null` elsewhere) and selfcost `task_loss`/`objective` obey
   the same boundary rule; `step_s`/`tok_s` stay per-step host intervals
   (on the async GPU path they measure launch intervals, not completion;
   their sum still spans the run wall, so `train.rate` run-rate holds).
4. `counters.check()` moved from every step to the eval boundary, after the
   `nan_guard` delta is counted (`trainer.py:726`). `MissingReport`
   semantics are unchanged at boundaries; a mechanism that stops reporting
   mid-interval now surfaces at the next boundary, and a signalled stop
   before any boundary skips the check (accepted per R3).

Parity evidence (recorded before edits, rerun after): 50-step CPU
`train_step` curve, seed fixed: losses/norms bitwise identical (max diff
0.0), final parameter checksum identical, eightbit coefficients for
k in {1,2,7,50} identical. Measured losses 8.4765987 -> 6.3950238.

Tests (OMP/torch threads 2): CPU suites test_step, test_step_syncs,
test_trainer, test_reproducibility, test_replay, test_adana, test_selfcost,
test_freeze, test_packing (minus the FLA-on-CUDA test): 74 passed.
GPU1 (CUDA_VISIBLE_DEVICES=1) test_graph + test_eightbit_arms +
test_eightbit_bucket: 28 passed, 2 failed pre-existing in this dirty tree
and unrelated to Phase 1 (eager fp4 forward bumps no lowbit stats here;
FLA backend import broken in this venv). GPU0 was full of foreign processes
(CUBLAS alloc failures there are environment, not code). Core:
test_journal (incl. new buffered-lifetime test), test_api_freeze,
test_counters: all passed. Ruff check + format and mypy clean on changed
files.

Core diff (separate repo, additive only): `journal.py` lifetime API above;
`api.txt` regenerated (only the `journal.Journal(...)` signature line
changes); `tests/test_journal.py` +1 buffered test. Pre-existing dirty core
changes (KINDS preflight/code_identity) untouched.

Bench: NOT MEASURED. No free GPU window: GPU0 ~14.9 GiB used, GPU1 ~4.5 GiB
foreign (> 2 GiB gate) at run time. Queue-ready:
`uv run python tools/phase1_bench.py --steps 200 --device cuda:1`
(new; refuses exit 2 while foreign memory exceeds 2 GiB, then runs the real
Trainer via `configs/train138m.toml` and prints journal `rate()` tok/s).
No speedup is claimed.

Debt: `tools/` consumers that format `StepResult.loss` as a float
(graph_arms, depth_reason, compile_bench, adaptive_bench) need a boundary
`float()` when next run; `bench_step.py` is unaffected. Journal `records`
list still grows unbounded in RAM (pre-existing; the bounded ring is a
later phase). SFT-mask per-step host reads (step.py masses) unchanged.

## HBM traffic model (2026-12-14)

Scope: `configs/production.toml` at wt-v3 `fdf4a12` + waves. layers=3,
d_model=768, n_heads=8, n_kv_heads=2, head_dim=64, d_ffn=3072, vocab=32768,
seq_len=2048, attn_pattern=kda,kda,gqa, c_lat=64, kda_chunk=64, embed_rank=128,
ffn_tsct_rank=256, weight_qat=ternary_native (block 0 int4), hi_precision_blocks=1,
activation_store=fp4, loop_passes=1, delta_experts=32/rank 32/topk 1, batch=1,
pack_docs=4 (8192 tokens/step), grad_checkpoint=true, cuda_graph=true,
optimizer=adamw (fp32 master), autocast bf16. Built parameter count 17,778,607.

Method: every tensor group that crosses HBM between kernels in forward,
backward and the optimizer. bytes = elements x dtype width x passes.
GEMM fwd = read A + read W + write C; bwd = read dC + read W + write dA +
read A + read+write dW. Quantised weights bill the whole chain per matmul
call: fp32 shadow read, int8 code read, fp32 STE write, bf16 cast read+write,
bf16 operand read. The checkpointed block forward is counted twice (real fwd +
recompute). CE internals include the autocast fp32 cast (verified on CPU
autocast: `aten::_to_copy` wraps `cross_entropy`, then log_softmax + nll each
materialise `[chunk, vocab]` fp32).

NOT RUN on GPU: the card was occupied (5.0 GiB / 11.2 GiB foreign), so every
number is a static model, not a measurement.

| category | GB/step | % |
|---|---|---|
| CE logits (head + fp32 CE chain) | 17.25 | 62.0 |
| activations | 4.49 | 16.2 |
| weights | 2.85 | 10.2 |
| optimizer state | 1.35 | 4.9 |
| casts | 1.08 | 3.9 |
| residuals | 0.53 | 1.9 |
| quant packs/scales | 0.25 | 0.9 |
| masks | 0.00 | 0.0 |
| **total** | **27.80** | read 15.37, write 12.44 |

Implied effective bandwidth at the journal's step_s median 0.3233 s: 86 GB/s.
That is far below the card, so the step is latency/fp32-bound; a traffic cut
buys time only in the clusters that are bandwidth-bound.

Largest tensor groups (GB/step): CE log_softmax bwd 3.22, CE log_softmax fwd
2.15 (x2 with recompute), CE cast bf16->fp32 1.61 and fp32->bf16 1.61, CE nll
fwd/bwd 1.07 each, head logits fwd 0.54 + recompute 0.54 + bwd 0.54, optimizer
scrub 0.57, AdamW 0.50, EMA 0.21, FFN GLU bwd 0.25 x3, FFN GLU fwd 0.15 x3,
KDA core 0.92 per KDA layer.

Measured profile clusters (as supplied: Mul 23.2, GLU 53.7, casts 58.8,
KDA ~85.8, memcpy 47.3, abs 10.4 ms; 279.2 ms of the 323.3 ms step) mapped to
the tensors this model bills:

| cluster | ms | tensors |
|---|---|---|
| KDA | 85.8 | chunk core fp32 chain: cumsum/exp, gram/qk per 32-tile, solve_triangular, 64-step state loop, write path (1.84 GB over the two KDA layers) |
| casts | 58.8 | `work_x = x.to(fp32)`, q/k/v/alpha promotion in `_chunks`, alpha branch fp32 linears, RMSNorm internal fp32, the fp32 CE round trip (the 17.25 GB CE chain is mostly fp32) |
| GLU | 53.7 | `silu(gate)*up` fwd/bwd over [8192,3072] x3 layers and the gate/up GEMMs feeding it |
| memcpy | 47.3 | `cat(q|k|v)`, conv transposes, `repeat_interleave`, checkpoint saved-tensor copies, optimizer copies |
| Mul | 23.2 | `silu(gate)*up`, `normed*gate`, `scale*code` STE reads, `a*k`/`a*q`, `x*x` in norms, residual adds |
| abs | 10.4 | ternary threshold `norm(1)`, int4 `abs().amax`, alpha floor/clamp comparisons |

Ranked savings (GB/step, % of 27.80, owner; (a) materialisation, (b) narrower
storage, (c) cast round trip, (d) in-place):

1. (a) Fuse CE into the head (online-softmax Triton CE, logits never exist):
   ~16.5 GB (59%). `loss.py` + `embed.py`. Needs a Triton kernel; NOT RUN.
2. (a) Drop the per-chunk CE checkpoint (4 logits chunks alive): 4.83 GB (17%)
   at +1.6 GiB peak. `loss.py`.
3. (c) KDA fp32 promotion removal (q/k/v stay bf16; only alpha fp32): ~1.4 GB
   (5%). `kda.py`.
4. (a) Tiled factor-GLU epilogue (implemented here): ~1.8 GB (6.5%)
   projected. `block.py` + `fused.py`.
5. (c) Cache the bf16 weight read (int8 code + one bf16 write per step instead
   of fp32 STE + cast per matmul): ~1.1 GB (4%). `quant.py`/`tsct.py`.
6. (d) Optimizer scrub: `nan_to_num_` + `mul_` are identity on a finite step:
   0.57 GB (2%). `step.py`.
7. (b) 8-bit Adam m/v: 0.28 GB (1%). `eightbit.py`.
8. (d) EMA: 0.21 GB (0.8%), or skip when the average is off. `trainer.py`.
9. (b) fp4 checkpoint storage of the block inputs: 0.02 GB (0.1%), and it
   changes the stored value (needs the fp4 bound + noise-band A/B). `model.py`.
10. bf16 factor cache for the tied head: 0.1 GB (0.4%). `embed.py`.

Implemented in this session (wt-v3, no commit):

1. `block._FactorGlu`: the ternary factorised FFN epilogue is tiled over
   d_ffn (GLU_TILE=512, two tiles = 16.8 MB, L2-resident), so `[tokens,d_ffn]`
   gate/up and their adjoints are never materialised; the backward recomputes
   tiles from the saved `x@u` operands and writes the four factor gradients
   directly. Projected 1.8 GB/step (6.5%) from the bandwidth model, NOT
   MEASURED. Parity: forward bitwise vs the materialising chain (fp32 CPU);
   gradient max |diff| 7.3e-12 (<=1e-6); bf16 A/B NOT RUN (GPU busy).
2. `model._tail`: the delta-expert correction is added and normalised in one
   `fused.residual_norm` call (the Triton kernel computes sum and norm from
   one row load), removing one full `[tokens,d]` write in fwd and one in bwd:
   0.025 GB/step (0.1%). Parity bitwise on the CPU eager path (same add, same
   norm expression; the Triton kernels share the same row math).


## sub-fp4 storage campaign (2026-12-14)

Scope: wt-v3 `569bb2c` + waves, production shapes from the HBM model above
(T = 8192 tokens/step, d 768, d_ffn 3072, vocab 32768, layers kda,kda,gqa). Bytes are
static (elements x width x passes) unless a GPU measurement is named. The card was free
(RTX 5070 Ti 372 MiB foreign, 5060 Ti 637 MiB), so the two kernels implemented below
ran on it; timings are warm (20 iterations after 5).

### Inventory: hot-path tensors stored wider than their consumer needs

| tensor | site | shape | stored | category | codec the consumer accepts |
|---|---|---|---|---|---|
| logits + CE chain | `loss.py:63,118-136`, `ce_fused.py:376`, `embed.py:52-54` | [8192, 32768] | bf16 512 MiB per materialisation | (a)(c) | fp32 sums never need a bf16 logits tensor; online-softmax CE holds none |
| KDA q/k/v/alpha/beta | `kda.py:322` | [1, 8192, 8, 64] x5 | bf16 42 MB -> fp32 84 MB | (c) | only alpha needs fp32; q/k/v feed bf16-tolerant matmuls |
| KDA `work_x` | `kda.py:243` | [8192, 768] | fp32 25 MB | (c) | the alpha branch is the only fp32 consumer |
| KDA state `S` | `kda.py:341` | [1, 8, 64, 64] | fp32 128 KiB, carried over 128 chunks | (a) | the recurrence is fp32 by design; part of the 0.92 GB/layer core |
| FFN GLU gate/up | `block.py:185-189` | [8192, 3072] | bf16 50 MiB each | (a) | tiled epilogue (implemented, §HBM) |
| quant shadow/code/cast | `quant.py:305-307`, `lowbit_mm.py:308`, `fp4_bwd.py:258` | per 2-D weight | int8/2-bit codes + fp32 shadow + bf16 cast | (b)(c) | one cached bf16 cast per step |
| optimizer master/m/v | `step.py:138,215`, `eightbit.py:94-108` | [params] | int8 moments + fp32 scales + fp32 master | (b) | int8 master is already an arm |
| EMA copy | `trainer.py:695-702` | [params] | bf16 | (b) | skip when the average is off |
| residual stream | `block.py:302-303` | [8192, 768] | bf16 12.6 MiB per hop | (d) | one write per add; fused residual_norm already halves it |
| RMSNorm work copy | `fused.py:148` | [8192, 768] | fp32 25 MiB per call | (c) | fp32 is the norm's own accumulation |
| embedding factors | `embed.py:43-46` | a [32768, 128], b [128, 768] | bf16 8 MiB + 0.2 MiB | (b) | int8/fp4 factors, one cached bf16 read |
| actstore | `actstore.py:129-196` | [8192, 768] | codes [8192, 384] u8 3.15 MB + scales [8192, 24] bf16 0.39 MB = 4.5 bits | (a)(c) | already fp4; the eager decode was the cost |
| hbit rotation | `hbit.py:43-52` | [8192, 3072], [8192, 768] | 8 butterfly stages, each a full copy; peak 144 MiB / 36 MiB (3x input) | (a) | one fused FWHT pass |
| hbit INT4 | `hbit.py:64-70` | [8192, 768] | 6 full fp32 passes, peak 36 MiB | (a)(d) | in-place round/clamp/mul |
| decode KV pool | `decode.py:123-140,430-432` | [1, 2, 2048, 64] | bf16 1 MiB/layer + 2 MiB fp32 upcast | (b) | int8/fp4 codec (implemented) |
| decode KDA S/conv | `decode.py:45-50` | [1, 8, 64, 64] | fp32 128 KiB + conv | (a) | fp32 recurrence |
| packed weight codes | `packed.py:131-197` | [n, k/2] | 4.5 bits/weight | (b) | already packed; read path only |

### Ranked (GB/step, % of 27.80; owner; codec)

1. CE materialisation ~16.5 (59%) - `loss.py`/`ce_fused.py` (head factors in `embed.py`).
2. KDA fp32 promotion ~1.4 (5%) - `kda.py`: q/k/v stay bf16, only alpha fp32.
3. FFN GLU tiling ~1.8 projected (6.5%) - `block.py`/`fused.py` (implemented, §HBM).
4. quant bf16 weight read ~1.1 (4%) - `quant.py`/`tsct.py`.
5. optimizer scrub 0.57 (2%) `step.py`; 8-bit Adam 0.28 `eightbit.py`; EMA 0.21 `trainer.py`.
6. hbit rotation + INT4: ~26 ms/pass measured (8% of a 323 ms step) when `hbit_bits=4`, 0 in production - `hbit.py` (owned here).
7. actstore decode: 5.2x faster (0.383 -> 0.074 ms per [8192, 768]), peak 90 -> 12 MiB - `actstore.py` (owned here).
8. embed factor cache ~0.1 (0.4%) - `embed.py` (owned here).
9. decode KV: pool 1 MiB -> 544 KiB (int8) / 272 KiB (fp4) per layer at 2048; prefix snapshots 1.9x / 3.9x more per byte - `decode.py` (owned here).

### Implemented here (wt-v3, no commit)

1. `decode.py` KV codec: `DecodeSession(kv_mode=...)` stores the GQA pool as int8 codes
   (fp32 group-32 scale) or fp4 E2M1 codes (bf16 scale, actstore's format); `read()`
   decodes to the model dtype, so the attention math is unchanged. Prefix-cache
   snapshots store the compressed pool, and a restore is byte-identical.
   Parity on the tiny fixture (head_dim 32): int8 logits rel 6.3e-5, fp4 9.7e-4
   (20-step, 20/20 argmax; both far under the accepted nvfp4 activation bound
   0.085-0.101). Snapshot bytes on the mixed fixture: bf16 25.5 KiB, int8 14.0,
   fp4 11.8; the GQA pool alone 1 MiB -> 544 -> 272 KiB at 2048. The fp32 matmul
   operand is unchanged, so the step-time win is the read, not the upcast; the
   cache-capacity win is the larger one.
2. `actstore.py` fused fp4 decode (`_load_fp4_kernel`): nibble -> E2M1 level ->
   group scale in one Triton pass, replacing the eager chain that wrote six fp32
   [n] temporaries. Measured [8192, 768] bf16: 0.383 -> 0.074 ms (5.2x), peak
   allocation 90 -> 12 MiB (7.5x, = the output). Bitwise equal to the torch path.

Gates: 63 targeted tests (56 before + 7 new), ruff and mypy clean on the changed
modules; the dtype ledger has a campaign note in `research/DTYPE-LEDGER.md`.

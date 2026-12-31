# V3 / C++ / Rust audit: should the engine be rewritten from scratch?

Date: 2026-12-12. Scope: read-only audit of `/home/sehaxe/dormouse2/wt-v3` (branch `v3`) and `/home/sehaxe/dormouse2/train` (branch `config-budget`, dirty tree). CPU only for local runs. No edits except this file. Web sources labelled [W]; repo sources labelled [R] with file:line. Estimates I made are labelled PROJ.

## 1. wt-v3 actual state

| fact | value |
|---|---|
| wt-v3 HEAD | `2baf6a3` "research: the shipping stack is 9,806 lines, the other 11,248 is bloat", branch `v3` |
| train HEAD (config-budget) | `f9c22f5` "decode: a prompt shorter than 64 tokens crashed the first forward" |
| merge-base | `2baf6a3` = wt-v3 HEAD itself. Commits each side: **wt-v3 0 ahead, train 7 ahead** (`247612d, a19823e, 5ab3181, c5faa61, b63b83a, 07284ab, f9c22f5`). All v3 work is uncommitted. |
| `git -C wt-v3 status --porcelain` | **2 lines**: `?? openspec/`, `?? v3/`. Modified/staged/deleted: **0**. |
| `--untracked-files=all` | **42 files** (40 source/spec + 2 `.lake` artifacts). `__pycache__` exists on disk but is ignored. |
| train working tree | dirty: ~44 modified files + untracked configs (config-budget work in flight). LOC below therefore counts the dirty tree, labelled as such. |

v3 tree on disk now (all untracked, at risk until committed):

| path | files / lines | contents |
|---|---|---|
| `v3/SPEC.md` | 24 lines, 1,339 B | table of 4 ops; states ops 1-2 implemented end to end, 3-4 spec+Lean only |
| `v3/check.sh` | 25 lines | 4 steps: openspec validate, lake build, reference tests, compare |
| `v3/reference/` | rmsnorm 36 + ternary 47 lines; tests 54 + 66 lines | float64 NumPy oracles, **16 tests** |
| `v3/kernel/` | rmsnorm 28 + ternary 47 lines | float32 **NumPy** kernels (not CUDA, not Triton) |
| `v3/compare/` | run 153 + old_engine 131 + spec 47 lines | tolerance parsed from OpenSpec; `IMPLEMENTED={rmsnorm,ternary}`, `PENDING={softmax,kda}` (`v3/compare/run.py:126-127`) |
| `v3/lean/V3.lean` | 106 lines | ternary clamp/nearest-even, masked-softmax, rms_zero, KDA hom/step lemmas; `#print axioms` at end |
| `openspec/` | 4 changes: rmsnorm-kernel, ternary-quant-kernel, masked-softmax-kernel, kda-recurrence-kernel | each: proposal/design/tasks/spec delta with `REQUIREMENTS: dtype=…; TOLERANCE: …` |

### check.sh result today

Default subagent PATH (no `~/.elan/bin`): step 1 passes, step 2 fails, `set -e` stops the rest:

```
==> 1/4 openspec validate (the spec is the source)
✓ change/kda-recurrence-kernel
✓ change/masked-softmax-kernel
✓ change/rmsnorm-kernel
✓ change/ternary-quant-kernel
Totals: 4 passed, 0 failed (4 items)
==> 2/4 lean build
./v3/check.sh: line 16: lake: command not found
```

With `PATH="$HOME/.elan/bin:$PATH"` (lake/lean exist there): **TRUE_EXIT:0, `==> v3 gate: PASS`**. Verbatim tail:

```
Ran 16 tests in 0.099s
OK
==> 4/4 kernel vs reference
[rmsnorm] case 0 shape=(2, 8) max_abs=9.175e-08 max_rel=1.461e-07 PASS
...
[ternary] case 4 shape=(2,) codes_exact=True max_abs=2.828e-17 max_rel=2.828e-08 PASS
[rmsnorm] PASS
[ternary] PASS
[softmax] PENDING: spec only, no kernel yet
[kda] PENDING: spec only, no kernel yet
==> v3 gate: PASS
```

Verdict: code is green; the gate is red only on PATH in a bare shell. Earlier-session claims (OpenSpec 4 passed, 16 ref tests, Lean axioms) reproduce. The two old-engine defects are real and documented in the analysis script (not run by check.sh): eps=0 zero-row NaN, no positive-eps guard (`v3/compare/old_engine.py:63-74`); tiny-scale clamp to 1e-8 silently zeros codes vs spec's unfloored mean|w| (`v3/compare/old_engine.py:103-110`).

## 2. Coverage vs production surface

Measured LOC (dirty tree, 2026-12-12): `train/src` **115 files / 29,361 lines** (model 54f/14,739; train 22f/5,609; optim 12f/3,098; top config/cli 6f/3,038; data 9f/1,350; eval 5f/883). At wt-v3 HEAD it was 107f/25,510. Sibling `dormouse-kernels/src`: 19f/9,046 lines, 56 `@triton.jit`. `core/src`: 11f/782. Gross Python surface ≈ **39.2k lines**; shipping subset per [R] `train/research/REPO-STRUCTURE.md:15` ≈ **16.2k** (9,806 train + ~5,800 kernels + 616 core, at its Dec-10 baseline; train has since grown, re-baseline before any cut).

| op / path | reference | kernel | compare vs old engine | production lines with NOTHING in v3 |
|---|---|---|---|---|
| RMSNorm | yes (f64) | yes (f32 NumPy) | yes (2 defects found) | — |
| ternary quant | yes (f64) | yes (f32 NumPy) | yes (1 defect found) | — |
| masked softmax | **spec + Lean only** | no | PENDING | GQA attn: `model/gqa.py` 277 + kernels `attn.py` 304 |
| KDA recurrence | **spec + Lean only** | no | PENDING | train kernel: `model/kda.py` 540 + kernels `kda_fla.py` 108 |
| MoE dispatch/grouped GEMM | no | no | no | `model/moe.py` 236 (note: MoE arm is cut from shipping stack, [R] REPO-STRUCTURE.md:56; delta experts ship) |
| optimizer Muon + AdamW8bit | no | no | no | `optim/muon.py` 399 + `optim/eightbit.py` 915 + Triton step |
| trainer / CUDA-graph step | no | no | no | `train/trainer.py` 1,011 + `train/graph.py` 523 |
| data / checkpoint / decode | no | no | no | `data/` 1,350 + `train/checkpoint.py` 576 + `model/decode.py` 770 |

**Coverage: v3 kernel = 75 lines = 0.26% of train/src (29,361), 0.76% of the 9,806 shipping budget.** Implemented surface (ref+kernel, 158 lines) = 0.54%. Of the 4 spec'd ops, 2 have kernels and both are NumPy toy kernels, not GPU kernels. Every production-critical training path (KDA chunk, GQA, optimizer, trainer, data) has zero v3 coverage. v3 today is a spec/oracle harness, not an engine alternative.

## 3. What the hot paths actually are (corrects the brief's premise)

The brief says hot paths are "Triton kernels + cuBLAS GEMMs via torch._scaled_mm". Evidence:

- GEMM: `model/lowbit_mm.py` calls `torch._scaled_mm` (forward :597,:602; backward :499,:526) — that **is** cuBLAS FP8/NVFP4 with the per-token scale in the GEMM epilogue (docstring :19-23). Measured in that file: int8 `_int_mm` path 98 TFLOPS end-to-end vs 604 for nvfp4 (:25-28), which is why int8 is not shipped. Triton in this file is only the quantise/pack kernels (4 `@triton.jit`, :143-216).
- **But production config has `lowbit_mode = "off"`** (`configs/production.toml:26`, also `loop_passes = 1`, `loop_spectral = 0.0`), so the shipping GEMM falls back to dense bf16 `F.linear` (`lowbit_mm.py:704`). The _scaled_mm/FP4 path is an experiment arm (hence REPO-STRUCTURE cuts `fp4_bwd` etc.).
- Launch overhead: already removed for training. `train/graph.py:1-5` captures one whole optimizer step as a CUDA graph, replay = one `cudaGraphLaunch`; Muon Newton-Schulz is deliberately outside the captured step (:17).
- Triton surface: 7 files / 22 `@triton.jit` in train/src; 56 in kernels/src. It is the pack/fuse/optimizer-step layer, not the GEMM.

### What C++ (CUDA via nvcc) would actually buy

| hoped gain | honest assessment |
|---|---|
| FP4/FP8 tensor cores | **Nothing new.** Already reached via `torch._scaled_mm` → cuBLAS. C++ would call cuBLASLt/CUTLASS — the same libraries. NVFP4 (e2m1) needs Blackwell-class (sm100/sm120); a rented H100 (sm90) has no FP4 tensor cores at any language — max is FP8. Portability sm90↔sm120 needs arch-specific GEMM tuning in both Triton and CUTLASS; Triton JITs per arch at first launch, nvcc needs a fatbin build matrix. |
| Fusion epilogues Triton can't do | Marginal. Triton already fuses packs/scales; _scaled_mm already fuses the dequant epilogue. Real C++-only headroom: persistent kernels, TMA/cluster on Hopper, CUTLASS grouped GEMM for MoE — but MoE is not in the shipping stack, and none of this is proven needed by a profile. |
| Launch overhead | Already captured by CUDA graphs for the training step. C++ host code helps only uncaptured eager paths (decode loop, trainer Python). Measure first. |
| Determinism/debuggability | **Worse.** Hand-written backward for KDA chunk / ternary STE / Muon in C++ re-opens the project's known silent-zero-gradient failure class (3126 fwd / 0 bwd with green tests, per repo AGENTS.md). Python `custom_op` + Triton keeps torch autograd and the counters gate (`MissingReport` refuses the run). Compile-debug loop in nvcc/CUTLASS is slower than Python/Triton iteration. |

### Kernel-by-kernel port difficulty (PROJ)

| kernel | difficulty | why |
|---|---|---|
| RMSNorm, ternary pack/scale, softmax, grad-clip, 8-bit Adam step | trivial | elementwise/reduction; v3 oracle already exists |
| fused norm+cast, GQA decode attention | templated | use FlashInfer/cuDNN attention, do not hand-roll |
| MoE dispatch + grouped GEMM | medium-hard | routing/capacity/grouped epilogue; also not shipping |
| KDA chunkwise training kernel (fwd+bwd) | **hard** | sequential decay + WY representation, chunk state carry, causal masking; v3 spec exists, kernel still pending after the v3 session — this is the pacing item |
| quantised GEMM beating cuBLAS `_scaled_mm` (per-token + per-block scales, fused epilogue) | **hard** | must beat a tuned library, not just match it; CUTLASS templating/tuning per arch |

### Cost estimate

Gross port surface ≈39k Python lines; shipping subset ≈16.2k (Dec-10 baseline). The repo's own estimate [R] REPO-STRUCTURE.md:133-134: "a Rust trainer is 2-3× the lines and loses autograd"; a CUDA port "adds ~15k lines and loses custom_op/autograd". A C++ training engine (autograd, trainer, data, checkpoint, graph capture, optimizer) lands at PROJ 25-40k C++ lines. Calibration: the v3 session produced 158 lines of NumPy for the two trivial ops and left KDA/softmax kernels pending; train git history shows high commit velocity (509 commits since 2026-12-01) but those are small fixes, not kernel rewrites. **Full C++ engine: agent-months, dual maintenance until parity, first trainable model months away (PROJ).**

## 4. Rust reality check for TRAINING [W]

| framework | training? | custom kernels | CUDA graphs | optimizers | verdict for replacing our trainer |
|---|---|---|---|---|---|
| **candle** (HF) | yes — VarMap + backward_step training loops (candle-book MNIST training) | `CustomOp1/2/3` with `cuda_fwd` + hand `bwd` (`candle-core/src/custom_op.rs`); kernels via cudarc (cuBLAS/cuBLASLt/f8 features) compiled CUDA/PTX, or new **cuTile** JIT in Rust (requires Rust 1.89+, CUDA 13.2+, Hopper 13.3+, `tileiras`, sm80+) [candle-book cuTile guide] | **No mainline API.** Issue #3002 (2025-06): maintainer "No roadmap"; #3651 (2026-06) still proposing `CudaGraph::capture`; downstream candle-vllm implements graphs itself. Param-cache PR #3598 helps capture downstream. | candle-nn exports only **SGD + AdamW** (`candle-nn/src/lib.rs`, `optim.rs`). No Muon, no AdamW8bit — both must be written. | Most direct path for our CUDA kernels (cudarc→cuBLASLt/CUTLASS, PTX), but we would write: Muon, AdamW8bit, KDA custom op+bwd, ternary quantised GEMM, and graph capture ourselves. |
| **mistral.rs** | **inference only** — docs describe a runtime: paged attention, decode/verify CUDA-graph capture in `pipeline/cuda_graph.rs`, flash-attn v2/v3, cuTile quantised linears/MoE, NVFP4 on Blackwell+CUDA13.3 [docs.mistralrs.dev] | via candle + own CUDA | yes (inference decode) | n/a | Disqualified for training. Useful as a pattern reference for §5 GPU inference (graphs done right in Rust). Our arch (ternary/KDA/TSCT) is not a supported model family; a new pipeline would be needed anyway. |
| **burn** (tracel-ai) | yes — tensor autodiff (first-order only), modules, training env [burn.dev] | CubeCL Rust DSL → CUDA/ROCm/Metal/Vulkan/wgpu; portable, but not a Triton-equivalent for chunk kernels/scaled_mm epilogues | burn 0.22 release mentions "graph capture" ambiguously (autodiff graph vs CUDA graph unclear from release notes) | **Best Rust coverage: SGD, Adam, AdamW, Adafactor, Adan, LAMB, Lion, Muon, RMSprop** [docs.rs burn-optim] | Credible trainer, two blockers: (1) **quantization-aware training not supported yet** (burn crate docs: PTQ to 8/4/2-bit + FP8/FP4 only) — our ternary QAT is the core training path; (2) 0.22 was a breaking API overhaul (backend generics removed, burnpack format) — churn risk. CubeCL kernel maturity for KDA chunk is unproven. |
| **tract** (Sonos) | **inference only** — "neural-network inference engine", loads ONNX/NNEF/TF, no autodiff/training [github.com/sonos/tract] | CPU/GPU inference kernels for standard ONNX ops | n/a | n/a | Disqualified for training. Custom ternary/KDA ops would need ONNX export of non-ONNX ops — not viable. |

Debug velocity: Rust compile times, trait/generic friction, and immature kernel DSLs (cuTile/CubeCL) are all slower than Python+Triton for the edit-run cycle this project lives on. wgpu (candle/burn) buys portability we do not need: we rent NVIDIA GPUs.

## 5. Inference-only Rust path (the "own engine" that makes sense)

Current dorm-runtime facts (correcting the brief's numbers):

- It is **C++17, not Rust**: one 84,832-byte binary, model 8,197,422 bytes [R] `research/RUNTIME-RELEASED.md:9-14`. Tag v0.1.1 exists **locally (`deafe24`), not pushed** [R] `research/RUNTIME-V011.md:51-53` — "published v0.1.1" is not accurate per repo files.
- Packed CPU decode: **946 tok/s 1-thread, 2,522 tok/s 8-thread** [R] RUNTIME-V011.md:7-11 (brief said 935/2511; repo gate figure is 2,503.9 tok/s, REPO-STRUCTURE.md:137). Bit-identical greedy: 64/64 tokens, 2 prompts, 1 and 8 threads [R] RUNTIME-V011.md:27.
- Scope limits are large: checkpoint is **GQA-only, no KDA state**; exporter **refuses KDA + 12 passes**; no prefill batching [R] RUNTIME-RELEASED.md:37-40. Current C++ size ≈1,079 lines [R] REPO-STRUCTURE.md:132.

Yes — a Rust/C++ inference runtime can be the shipped "own engine" while training stays Python/Triton. That is already the repo plan [R] REPO-STRUCTURE.md:118,132,150: Rust runtime, loader safety + one binary, gate ≥2,503.9 tok/s, hash-identical greedy 3 prompts × 128 tokens, 10-min `.bin` fuzz clean; budgeted 1,100-1,400 lines, 40 h (PROJ, repo's own numbers).

A **GPU** Rust inference runtime would additionally need (PROJ +2,000-4,000 lines over the CPU port, total 3.5-5.5k vs 1,079 today): cudarc context/stream + CUDA-graph capture (mistral.rs proves the pattern in Rust [W]); ternary GEMV decode kernel (batch-1, memory-bound, unpack+scale — port of the packed CPU kernel) and prefill GEMM via cuBLASLt (cudarc) or cuTile; per-token **KDA recurrent decode** kernel in fp32 state (simpler than the chunk training kernel, but must match train numerics); GQA KV cache (paged); tokenizer/sampler on CPU. The exporter gaining KDA is prerequisite work in either language.

## 6. Minimal-PyTorch alternative (verified)

[R] `train/research/REPO-STRUCTURE.md` exists (13,843 B, 2026-12-10): shipping stack budgeted at **9,806 lines** (§1 table: KDA/GQA stack 1,735; ternary+TSCT 1,230; delta 62; loops 170; actstore 140; graph 310; Muon+8bitAdam 1,531; BPB 166; checkpoint 640; SFT 787; serve 465; config/CLI 1,030; trainer 1,515; plumbing 25), deleting **11,248 lines** = §2A whole modules 7,023 + §2B trims 4,225. Caveat: measured at 21,054 train lines (Dec-10); current dirty tree is 29,361, so re-baseline first.

Delete list §2A (module: lines — current tree has grown, approx): memory bank `slots/keystore/coded_facts/memory_ffn/memory_rows/memory` (~1,848 @Dec-10); FP4 compute arms `fp4_bwd/ivf/patch/pyramid/parallax/local/scan/vision` (~1,198; production `lowbit_mode="off"`); adaptive compute `selfcost/passes/passsignals/mtp/mod/mor/token_merge/tape/scratchpad` (~1,373); `selfmod/steering/spectral` (~789; `loop_spectral=0.0`); optimizer arms `adana/flip/rowlr` (~529); eval extras `abstention/verifier/es/reward` (~778); `minhash/grounding` (~169); `moe` (~164-236, delta experts ship instead); `turing/pass_sweep` (~175). Keep Python/Triton training intact: model/block/kda/gqa/quant/lowbit_mm/packed/tsct, graph, muon/eightbit(+triton), checkpoint/resume, SFT data, trimmed config/cli/trainer. Repo migration estimate §8: steps 1-7 ≈57 h (re-baseline not included), step 8 Rust runtime +40 h ≈ **97 h total**.

## 7. DECISION

Options ranked (LOC = new/changed engine lines; tok/s risk = risk to training throughput; TTFM = time to first model from that stack):

| # | option | LOC | tok/s risk | TTFM | what breaks |
|---|---|---|---|---|---|
| **A** | **Minimal PyTorch: delete to ~9.8k train (+~5.8k kernels)** | −11k net, no new engine | ~0 if gates pass (20-step logits diff 0, BPB ±0.01, same-window tok/s) | immediate (same engine, same checkpoint path) | experiment arms (memory bank, FP4 compute, adaptive passes, MoE arm, selfmod) deleted; old configs refused by name (LoudError) by design |
| **B** | **Rust inference runtime + Python training** (A's step 8, or standalone) | +1.1-1.4k CPU Rust (+2-4k GPU later) | none to training; inference gate ≥2,503.9 tok/s hash-parity | 40 h CPU port (repo est.); GPU path +weeks (PROJ) | nothing training-side; C++ runtime becomes legacy; exporter must gain KDA |
| **D** | C++ CUDA kernels only for hot paths (behind torch custom_op) | +2-5k CUDA/C++, 0 Python deleted (dual path) | unknown upside; parity risk medium-high; justified only by profile | 1 kernel ≈1 session trivial, KDA chunk = weeks | build matrix sm90/sm120, per-kernel autograd rewrite, slower debug loop |
| **C** | Full Rust training rewrite (candle) | port 9.8k-Python shipping trainer at 2-3× lines ≈20-30k Rust + custom ops (Muon/AdamW8bit/graph capture written from scratch) | **high**: no mainline CUDA graphs, cuTile immature (CUDA 13.2+/tileiras), no Muon/8bit stock | months (PROJ agent-months), dual maintenance until parity | torch autograd + counters gate, Triton ecosystem, CUDA-graph trainer, checkpoint compat. Burn variant trades this for: Muon stock ✓ but QAT ✗ (blocker) |

**DECISION: Primary = A (minimal PyTorch). Fallback/parallel = B (Rust inference runtime; this is where Rust actually wins — one safe loader binary, no torch). D only if a profile shows a Triton kernel dominating step time AND a C++ spike beats it same-window. C rejected now** (revisit only if candle ships CUDA-graph capture + Muon, or burn ships QAT). v3's role regardless: spec/reference/Lean oracle — commit the 42 untracked files before they are lost, and extend its compare harness only when a kernel in any language needs a gate.

First 3 concrete steps + gates:

1. **Commit v3 + re-baseline.** `git add v3 openspec` in wt-v3 (reviewed, 40 source files); fix check.sh PATH (prepend `$HOME/.elan/bin` or document elan requirement). Gate: `./v3/check.sh` exit 0 in a clean shell; recount train/src LOC and refresh REPO-STRUCTURE budget against the 29,361-line dirty tree. Refs: `v3/check.sh:16`, REPO-STRUCTURE.md:10.
2. **Delete §2A safe class + trim §2B compare-first files** (loops, lowbit_mm, quant, model) with config refusal for removed keys. Gate: `make check` green; 20-step logits diff **exactly 0** on `configs/production.toml` vs pre-cut checkpoint; BPB within ±0.01; configs with `slots`/`keystore`/`loop_passes>1`/`lowbit_mode="nvfp4"` fail with named `LoudError`; training tok/s same-window within ±2%. Refs: REPO-STRUCTURE.md:90-94,148.
3. **Rust CPU runtime port** (packed kernel + loader + fuzz). Gate: ≥2,503.9 tok/s on the same host/window as the C++ baseline (946 @1thr / 2,522 @8thr, RUNTIME-V011.md:10); sha256-identical greedy output, 3 prompts × 128 tokens; 10-min `.bin` fuzz clean. (If D is profile-justified instead: extend v3 compare to the target kernel; gate parity ≤1e-5 rel on random tensors vs the Python reference **and** ≥+10% tok/s same-window, else delete the spike.)

## Sources

Repo: `wt-v3/v3/{SPEC.md,check.sh,reference/,kernel/,compare/,lean/V3.lean}`, `wt-v3/openspec/changes/*/specs/*/spec.md`, `train/research/{REPO-STRUCTURE.md,RUNTIME-V011.md,RUNTIME-RELEASED.md}`, `train/src/dormouse_train/{model/lowbit_mm.py,model/kda.py,model/gqa.py,model/moe.py,train/graph.py,train/trainer.py,optim/}`, `train/configs/production.toml`, git logs of wt-v3/train. Web [W]: candle cuTile guide + custom_op.rs + candle-nn optim.rs/lib.rs (github huggingface/candle); candle issues #3002, #3651, PR #3598; cudarc README (github chelsea0x3b/cudarc); mistral.rs inference-runtime + cargo-features docs (docs.mistralrs.dev); burn crate docs + burn-optim Muon docs (burn.dev/docs.rs); tract README (github sonos/tract).

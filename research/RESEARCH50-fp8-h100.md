# RESEARCH50: FP8 path for H100 sm90 coexisting with sm120 FP4

Date: 2026-12-13. Researcher R33. Spec only: no `src/` edits, no runs, no
commit. Working tree `/home/sehaxe/dormouse2/train`.

Labels: **VERIFIED** = primary fetched this session (named). **LOCAL** =
measured/read in this repo (file:line). **UNKNOWN** = probe in §6 resolves
it; nothing invented. **DESIGN** = proposed here, unbuilt.

Question: H100 (sm90, no FP4 tensor cores) needs an FP8 GEMM path that
coexists with the consumer sm120 FP4 path, adapting DeepSeek-V3
fine-grained FP8 (1x128 activations / 128x128 weights, online scales,
FP32 promotion every 128) to *our* kernels (ternary weights, STE backward,
whole-step CUDA graph), with a capability-dispatch architecture and
accuracy gates vs BF16 (<0.25% rel. loss, V3 target).

## TL;DR

1. **Steal the design, not DeepGEMM-as-drop-in blindly.** DeepSeek's
   accuracy comes from three load-bearing pieces (VERIFIED V3 §3.3):
   fine-grained online scales (act 1x128, weights 128x128), FP32 promotion
   on CUDA cores every N_C=128 MMA elements, and precision islands
   (embed/head/gating/norms/attention in BF16/FP32, FP32 masters).
   None of the three exists in our current fp8 path (LOCAL below).
2. **Our ternary weights change the weight half of the recipe.** Codes
   {-1,0,+1} are exact in E4M3 (`lowbit_mm.py:14-17`), so DeepSeek's
   128x128 weight quantization is unnecessary and would *add* error if we
   folded per-channel scales into codes. Weight scale stays per-output-
   channel, applied in the GEMM epilogue (DESIGN §3). Activation side
   keeps DeepSeek's 1x128 tiling, grouping always along the contraction
   axis of each of the three GEMMs.
3. **Dgrad grouping is the divergence tripwire.** Block-wise (128x128)
   quantization of activation gradients diverged a 16B model at ~300B
   tokens (VERIFIED V3 App. B.2); tile-wise 1x128 fwd / 128x1 bwd is
   required. Our Dgrad and Wgrad therefore quantize per-token tiles along
   their contraction axes, never 128x128 blocks on the gradient operand.
4. **Dispatch once at startup, one signature both classes.** sm90a ->
   FP8 fine-grained; sm120 -> nvfp4 as today; sm100/older -> bf16 until
   probed. Binding lives only in `core/caps.py` (`# caps-allow`, MTS
   design §0.1/§4.2); callers never branch on device class.
5. **Two gates, both must pass:** fixed-checkpoint CE parity vs BF16
   ≤0.10% rel. (stricter than V3's 0.25%, per MTS-H100 §4.1) and a paired
   200-step ΔBPB ≤0.02 abs. Speed is reported only if parity passes
   (§6 kill criteria). Backward non-GEMM is 55% of step locally (LOCAL,
   `DEEPSEEK-STACK.md:307-310`), capping any GEMM-only win near ~1.5x.

## 1. DeepSeek FP8, exactly as published (VERIFIED)

Source: arXiv:2412.19437v2 HTML §3.3.1-3.3.3, App. B.1-B.2 (fetched this
session); cross-checked `DEEPSEEK-STACK.md:131-158`.

| piece | spec | why load-bearing |
|---|---|---|
| GEMMs in FP8 | All three Linear GEMMs (Fprop, Dgrad, Wgrad) in FP8 E4M3; outputs BF16/FP32. "Theoretically doubles" BF16 GEMM speed (§3.3.1) | Fwd-only FP8 (ours today) leaves 2 of 3 GEMMs at BF16; Wgrad FP8 also enables FP8-cached activations |
| Precision islands | Embedding, output head, MoE gating, norms, attention stay BF16/FP32 (§3.3.1) | Cheap ops, catastrophic if low-precision; this is the class our nvfp4 failure lacked |
| Masters | Master weights + grads FP32; Adam moments BF16 (§3.3.1, §3.3.3) | Final update precision preserved despite FP8 operands |
| Activation quantization | **1x128 tiles** (per token, per 128 channels along K), scale = online amax/448 (E4M3 max), computed per tile, never delayed/history-based (§3.3.2 Fine-Grained + Online) | Per-tensor/per-row scales spend range on outlier channels; 1x128 isolates them |
| Weight quantization | **128x128 blocks** (per 128 in-channels x per 128 out-channels), online amax (§3.3.2) | Same outlier argument on the weight side; requires per-group scales *along the K axis inside the GEMM*, not standard FP8 GEMM (§3.3.2) |
| Accumulation | Tensor-core accumulator retains only ~14 bits on H800; at K=4096 two random matrices already show ~2% max rel. error (§3.3.2 Increasing Accumulation Precision). Fix: every N_C=128 MMA elements (4 WGMMAs) promote partials to FP32 registers on CUDA cores; per-group scales multiply there at negligible cost; two warpgroups overlap promotion with MMA so TC utilization holds (§3.3.2) | Without promotion, FP8 GEMM error *grows with K*; this, not the quantizer, is the accuracy ceiling at our K=832-8192 |
| Format | E4M3 everywhere (prior work used E5M2 for Dgrad/Wgrad); feasible only because fine-grained scales share exponent bits across groups (§3.3.2 Mantissa over Exponents) | E5M2's extra exponent range is *replaced* by grouping; do not copy E5M2 |
| Dgrad sensitivity | Block-wise 128x128 quantization of *activation gradients* diverges (16B MoE, ~300B tok); activation gradients are token-imbalanced with token-correlated outliers (App. B.2). Required: 1x128 fwd tiles, **128x1 bwd tiles** (grouping along contraction axis flips with GEMM direction) | Hard constraint on our Dgrad/dw grouping (§3) |
| Attention-output island | Inputs of Linear-after-attention (also used in attention backward) cached in custom **E5M6** with integral-power-of-2 scales, converted 1x128 -> 128x1 in backward without requantization error (§3.3.3) | Transpose-safe caching via pow2 scales; v1 candidate to *exclude* (keep BF16), see §3.4 |
| MoE comms | Dispatch in FP8 (pow2 scales), combine stays BF16 (§3.3.3) | N/A at experts=1 (LOCAL dormant); recorded for completeness |
| Validation | Rel. loss error vs BF16 **<0.25%** at ~16B/1.33T tok and ~230B/0.9T tok (App. B.1) | Our accuracy target (§5), but at 191M/800-step scale the *relative* bar must be met on a paired short run, not assumed from their scale |

DeepGEMM kernel facts (VERIFIED, repo README fetched this session):
SM90/SM100 only, CUDA 12.9+, PyTorch 2.3+; NT layout on SM90; SM90 scale
factors are **FP32** in a TMA-aligned transposed layout, SM100 packed
UE8M0 (`transform_sf_into_required_layout`); up to 1550 TFLOPS on H800
(README news line, conditions in linked PRs not fetched). Transposition
and FP8 casting are the caller's job (fuse into prior kernels).

## 2. Where we stand today (LOCAL, read this session)

`train/src/dormouse_train/model/lowbit_mm.py` is the only low-bit GEMM
surface. Its fp8 arm differs from §1 in every load-bearing respect:

| # | DeepSeek requirement (§1) | Ours today | file:line |
|---|---|---|---|
| a | Act scales 1x128 along K | **Per-token whole-row** scale: one `amax/448` per row over all K (`_quant_fp8_kernel`) | `lowbit_mm.py:218-226` |
| b | Weight scales 128x128 blocks (dense weights) | Ternary codes exact in E4M3; scalar per projection in `scale_b` (`sb` full of `scale`) | `lowbit_mm.py:14-17, 610-616` |
| c | FP32 promotion every 128 | None; relies on `_scaled_mm` tensor-core accumulation (~14-bit class, §1) | `lowbit_mm.py:614-616` |
| d | All 3 GEMMs FP8 | **Fwd only**; backward dense BF16 pair (`dx = g @ code`, `dt = g.t() @ x`) unless fp4-bwd armed | `lowbit_mm.py:524,549` |
| e | Online amax per tile | Online per row (same mechanism, wrong granularity) | `lowbit_mm.py:224` |
| f | FP8-cached activations for Wgrad | bf16 activation saved (`ctx.save_for_backward(x, ...)`) | `lowbit_mm.py:476` |
| g | Precision islands + eval guard | Eval guard exists (the NVFP4 lesson: CE 6.7651 vs 10.1807 dense, 11.49% per-row E2M1 L2 err, `NVFP4-WAS-WRONG.md:7-27`); islands implicit (only Linear goes low-bit) | `research/NVFP4-WAS-WRONG.md` |

Measured history that bounds expectations (LOCAL): int8 fwd reached only
98 TFLOPS end-to-end vs 604 nvfp4 on the same shape — epilogue passes kill
8-bit paths (`lowbit_mm.py:25-28`); the existing rent-bench FP8 probe
(`tools/rent_bench/bench_throughput.py:99-125`) already gates sm<90 out
and uses per-tensor `_scaled_mm` — it measures the tensor core, not a
training path. Our fp8-fwd-only arm has never been parity-gated against
BF16 the way §5 requires; its per-row scale is exactly the quantizer class
that produced the 11.49% L2 error above (at 4 bits; at 8 bits the error is
smaller but the outlier-channel mechanism is identical). **Status: the
current fp8 arm is a placeholder, not a near-miss.**

Also LOCAL: no `core/caps.py` exists yet, and no file in `train/src`
reads `get_device_capability` (search this session: 0 hits). Dispatch is
greenfield; MTS-H100 §0.1/§4 already designs its allowlist shape, which
§4 below adopts verbatim.

## 3. Adaptation design for our kernels (DESIGN)

Principle: **group along the contraction axis, chunk 128, promote every
128.** Ternary weights make the weight operand exact, so all quantization
error budget goes to the activation/gradient operands where DeepSeek
spends it — but in ternary form the "128x128 weight block" collapses to a
per-output-channel epilogue scale (§3.2). Everything else copies §1.

### 3.1 The three GEMMs, our shapes

Notation: `x[M,K]` activations, `Wcode[N,K]` ternary codes (exact E4M3),
`s[N]` learnable per-output-channel weight scale, `g[M,N]` upstream grad.
Effective weight `W = s[:,None] * code` (existing convention,
`lowbit_mm.py:14-17`).

| GEMM | contraction | quantized operand(s) | grouping (along contraction) | exact operand | scale application |
|---|---|---|---|---|---|
| Fprop `x @ W^T` | K | `x` -> E4M3 | **1x128** tiles along K: `sx[m, k/128]`, online amax (§1) | `Wcode` E4M3 codes, value-exact | `sx` per K-chunk in promotion step; `s[n]` per-column in epilogue |
| Dgrad `g @ W` | N | `g` -> E4M3 | **1x128 tiles along N** (per token over output channels) — the §1/App.B.2 128x1 rule, transposed | `Wcode^T` pack (codes per K-column), exact | `sg` per N-chunk at promotion; `s[n]` folded into `g` *before* quantization (`g' = g * s[n]`), so chunk scale absorbs it — no epilogue vector needed |
| Wgrad `g^T @ x` | M | `g^T` and cached `x` -> E4M3 | **128x1 tiles along M** for both operands (per 128 tokens); `x` cached FP8 from fwd but *requantized* along M (pow2-scale trick rejected v1, §3.4) | none — output `dt[N,K]` is the STE gradient for the fp32 shadow; must be FP32-accurate (§3.5) | per-M-chunk scales at promotion; output fp32 |

Hard rules (from App. B.2): the gradient operand is **never** grouped
128x128; grouping axis always follows the contraction axis as the GEMM
transposes. Fprop weight operand is never requantized from `s*code`
products (that would inject E4M3 mantissa error into an currently-exact
operand for zero benefit).

### 3.2 Why no 128x128 weight scales here

DeepSeek quantizes dense fp32 weights to FP8 online per 128x128 block
(§1). Ours are already ternary: `code in {-1,0,1}` is exactly
representable in E4M3 at scale 1 (`lowbit_mm.py:14-17,399-400`). The only
weight-side magnitude is the per-output-channel scalar `s[n]`, which is
*separable*: Fprop applies it per output column in the epilogue (one
vector multiply over N, fused into the GEMM epilogue or one extra kernel
flagged in §6 costing), Dgrad folds it into `g` pre-quantization (§3.1).
A 128x128 block scale cannot even express `s[n]` (it varies inside the
block), so the DeepSeek weight layout is not merely unnecessary here —
it is the wrong shape. **DESIGN verdict: weight blocks deleted from the
recipe; epilogue/pre-scale carries `s[n]`.** The scale-grad identity
trick already in the dw path (`lowbit_mm.py:552-577`, dense
`sum(g * (x @ code^T))` instead of the cancellation-amplified
`sum(dt * code)`) is retained unchanged under FP8 Wgrad.

### 3.3 Kernel shape (two candidate implementations, probe picks)

Candidate A — **DeepGEMM `fp8_gemm_nt`** (sm90): vendor kernel, FP32
TMA-aligned scales (README §1). Needs: act quantizer kernels emitting
1x128 scales in DeepGEMM's transposed/TMA layout
(`transform_sf_into_required_layout`), weight operand as exact E4M3 codes
transposed NT. Promotion N_C=128 is internal to DeepGEMM's design lineage
but **UNKNOWN** whether the shipped kernel promotes at 128 or accumulates
plain wgmma — probe §6 measures rel. error vs K directly, which decides
it. Risk: DeepGEMM's blockwise scale layout assumes scales per
(K-block x N-block); our per-column `s[n]` epilogue may need a custom
epilogue or a post-multiply pass (costed in §6).

Candidate B — **Custom Triton/CUDA sm90a kernel**: quantizer fused into
producer epilogue (RMSNorm+quantize already publish packs today,
`lowbit_mm.py:259-272` `register_fused_pack` — extend kind `"fp8"` with
1x128 scales instead of fp4's per-16 layout); GEMM = wgmma E4M3 with
K-loop in 128-chunks, FP32 promotion at chunk boundaries (two-warpgroup
overlap, §1), TMA loads, per-column `s[n]` epilogue. This is the
DeepSeek §3.3.2 design implemented literally, and the only candidate
that guarantees promotion. Cost: real kernel work (est. 3-5 c per
`DEEPSEEK-STACK.md:155-158`, plus the §6 probe).

Candidate C — **`torch._scaled_mm` rowwise** (current arm, upgraded
scales): cuBLAS/CUTLASS rowwise FP8 (`scale_a [M,1]`, `scale_b [1,N]`) is
the per-token granularity we already exceed at 1x128. Whether torch
accepts *blockwise* `scale_a [M, K/128]` on sm90 is **UNKNOWN** this
session (the rent-bench probe only tries per-tensor, `:109-112`); §6
probe arm 3 settles it in one run. If it accepts blockwise act scales
with per-column weight scales and promotes internally, C is the cheap
path; if it silently falls back or refuses, C is dead — do not ship a
residual-based fallback.

All candidates: activations cached FP8 (1x128 codes + scales, ~1.06 B/elem
vs 2 B bf16) for Wgrad, replacing the bf16 save (`lowbit_mm.py:476`);
quantizer runs once per activation and is shared by gate/up projections
reading the same tensor (existing `_PACKS` cache, `:242-251`, keyed
weakref+version — reuse, extend kind).

### 3.4 Precision islands and cache policy (copy §1, minus E5M6 v1)

Unchanged from today and from §1: embedding, head, gating/router, norms,
attention (incl. KDA internals) stay BF16/FP32; only Linear projections
(`ternary_linear` sites, `lowbit_mm.py:705-758`) enter the FP8 path.
Master shadow + grads stay as today (fp32 shadow via STE); AdamW8bit
moments stay (divergence from DeepSeek's BF16 moments is LOCAL-existing,
not introduced here; §6 paired gate covers it).

DeepSeek's E5M6 island for Linear-after-attention inputs (§1) is
**excluded from v1 (DESIGN)**: our attention-output projection inputs
keep a BF16 cache. Cost is memory only (~1 B/elem on those tensors);
benefit is deleting a custom format + pow2-scale machinery before the
parity gate proves we need it. Revisit only if the §6 loss probe fails
with failures localized to attention-output projections.

### 3.5 Wgrad accuracy contract

`dt` feeds the fp32 shadow through STE. The dw-scale identity
(`lowbit_mm.py:552-577`) already routes the scalar-scale gradient around
quantization error; under FP8 Wgrad the same identity must hold
(dense recomputation of `sum(g * (x @ code^T))`, one extra GEMM — keep
it, it is the measured-safe path). `dt` itself: FP8 Wgrad with per-M
128x1 tiles + promotion; gate is §5's paired-run ΔBPB, not a per-GEMM
tolerance alone, because STE absorbs bounded gradient noise but App. B.2
shows unbounded divergence is possible when grouping is wrong.

## 4. Capability-dispatch architecture (DESIGN, adopts MTS-H100 §0.1/§4.2)

One startup binding site, `src/dormouse_train/core/caps.py`, called once
before the first step, never mid-step; every backend-naming line carries
`# caps-allow: startup dispatch`; no other file may name a backend or read
device capability (grep gate stays 0 elsewhere, MTS-H100 §0.1). Callers
use one signature set on every class (`scaled_mm(a, b, *, direction)`,
`quantise`, …); shapes/dtypes/counters/tolerance contract identical;
ternary weight format identical (fp8/fp4 is the GEMM operand path, not the
weight format — MTS-H100 §4.2).

| device (CC) | binding | scales | notes |
|---|---|---|---|
| sm90a H100/H800 (9,0) | **FP8 fine-grained** (§3, candidate §6 picks) | FP32, per §3.1 groupings | No FP4 tensor cores on Hopper; an fp4 request here must refuse loudly at startup (`LoudError`), never silently cast-emulate. `wgmma`+TMA available (sm90a) |
| sm120 consumer (12,0) | nvfp4 as today (`lowbit_mm.py` fp4 fwd; fp4-dx refused under graph per MTS-H100 §4.2 precedent; dw gated) | e4m3 packed block scales (existing) | Unchanged; this design adds nothing to the sm120 path |
| sm100 (10,0) B200-class | bf16 dense until separately probed | — (future: packed UE8M0, DeepGEMM README) | Out of scope; dispatching FP8-sm90 layout here would be wrong-scale-format |
| anything else / CPU | bf16 dense; lowbit flag on => `MissingReport` at first boundary check (counter never fires) | — | Existing counter discipline (`lowbit_mm.py:62-63,113-121`); enabled-but-unrun is a failure, per repo law (AGENTS.md: flag on -> counter grew) |

Startup journal record: `{device, cc, backend, quantizer kind, N_C,
scale dtype}` written once per rank (mechanism->counter registry,
MTS-H100 §4.3); an sm90 run journaled as fp4 (or vice versa) is a
parity-gate failure by construction. Mixed-class clusters (H100 train +
consumer serve?) are **not** supported by dispatch: checkpoint stores
ternary codes + fp32 shadow, which is class-independent, but a run binds
one backend per process at startup — cross-class resume rebinds and must
re-pass §5 parity. No runtime switch, no fallback branch in the op
(replace-in-place per change, MTS-H100 §0.1).

Dtype census delta on sm90 (recompute, don't copy — MTS-H100 §4.3): FP32
scale tensors for act tiles (`M x K/128` per cached activation) + bf16
`s[n]` unchanged. At M=8192,K=2048: 8192x16 fp32 = 512 KiB per cached
activation vs fp4's packed e4m3 census; journaled per class.

## 5. Accuracy gates vs BF16 (the contract)

Target: **<0.25% relative loss error vs BF16** (VERIFIED V3 App. B.1, at
16B/230B scale). Our ship gate is stricter where the protocol allows it
(MTS-H100 §4.1). Eval-under-lowbit is banned in all measurements
(`NVFP4-WAS-WRONG.md` protocol: `autocast(enabled=False)`, lowbit off for
the reference number — the fp8 CE is then measured as an explicit
train-mode forward over heldout batches, never via the eval path).

| gate | measurement | pass | fail action |
|---|---|---|---|
| G1 GEMM rel. error | Each of Fprop/Dgrad/Wgrad vs fp32 reference (`@` in fp32), production shapes, K up to 8192; random + outlier-injected operands (one channel x50) | max rel. err ≤0.5% at every K, no growth trend vs K (promotion working; plain wgmma shows ~2% at K=4096 per §1) | Promotion absent/broken: candidate rejected (§3.3), not tuned around |
| G2 Fixed-ckpt CE parity | Healthy production checkpoint; heldout CE bf16 vs fp8-path forward, same batches | **≤0.10% rel.** (ship), ≤0.25% (V3 bound, absolute ceiling) | >0.10%: localize per-projection (bisect like `NVFP4-WAS-WRONG.md:15-27`); >0.25%: kill arm |
| G3 Paired training probe | 200 steps, same seed/data/order, bf16 vs fp8-all-3; EMA loss rel. err + ΔBPB@200 | rel. err <0.25% **and** ΔBPB ≤0.02 abs (existing paired bound) | Divergence/spike = App.B.2 signature: check Dgrad grouping first, then island (§3.4) |
| G4 Quantizer SQNR sanity | `tools/quant_error.py` extended: act 1x128 fp8 vs per-row fp8 vs bf16 on real activations | 1x128 SQNR ≥ per-row +6 dB on outlier tensors (mechanism check) | Quantizer bug, not a tuning knob |

G3 is the decisive gate; G1/G2 exist to localize failures cheaply before
spending a training run. A 200-step pass does **not** prove 1.33T-token
stability (V3's scale) — it proves the mechanism at our scale; the
standing repo rule (paired Δloss ≤0.02 @200) is the arbiter we already
trust.

## 6. Decisive microbench + loss probe spec (run on one rented H100, Gate 0 first)

No H100 is available locally (LOCAL: dev cards are sm120 5070 Ti/5060 Ti,
`DEEPSEEK-STACK.md:12-14`); this probe runs on the MTS/rented H100 from
MTS-H100 Gate 0 (§1 T1/T3) before any kernel code. Kit exists:
`tools/rent_bench/probe_gpu.py` + `bench_throughput.py` (extend, don't
fork). Probe order matters: B1-B3 are one script, one rental hour.

### B1. Capability + peak census (extend probe_gpu)

Record: CC (9,0 expected), SM count (full 144 SXM / 114 PCIe vs MIG),
theoretical peaks from `nvidia-smi` clocks. **UNKNOWN**: SXM vs PCIe die
changes both peaks (BF16 ~989 vs ~756 TFLOPS class, FP8 2x) — every
TFLOPS below is reported against the *measured* bf16 peak on this die,
never a datasheet number.

### B2. GEMM arms × shapes (the speed question)

Shapes: production Linear shapes from the 191M config (read at probe
time) plus stress set `M×K×N ∈ {8192³, 8192×2048×8192, 32768×832×2048,
2048×4096×4096}`. Arms, all timed with quantizers *inside* the timed
region (an FP8 GEMM without its quantizer is a datasheet, not a path):

1. bf16 `@` (reference, denominator).
2. `torch._scaled_mm` per-tensor (existing probe arm, `bench_throughput.py:99-125`).
3. `torch._scaled_mm` blockwise attempt: `scale_a [M, K/128]`, `scale_b [1,N]` (and `[N/128, K/128]` variant) — record accept/refuse verbatim.
4. DeepGEMM `fp8_gemm_nt` with 1x128 act scales in required layout.
5. Composite: Triton 1x128 quantizer (`lowbit_mm.py` fp8 kernel extended,
   §3.3) + best of 2-4 (measures quantizer tax honestly).

Report per arm/shape: TFLOPS, achieved % of measured bf16 peak (arm 1),
quantizer overhead % (arm5 - arm2/4), peak VRAM delta. Warmup ≥20 (per
RUNBOOK shape), median of ≥100 iters, clocks locked or noted.

### B3. Promotion test (the accuracy question)

Same shapes, K ∈ {1024, 4096, 8192}: fp32 reference vs arms 2-4,
random-normal and outlier-injected operands. Plot max/mean rel. error vs
K. **Decisive read:** error flat vs K => promotion present (DeepGEMM or
torch internals); error growing to ~2% at K=4096 => plain accumulation
(§1) => candidate B (custom kernel, §3.3) is mandatory, budget 3-5 c.

### L1. Loss probe (needs the winning arm only, in `lowbit_mm.py` behind caps binding)

Run G2 then G3 (§5) on the H100. L1 is *not* run on sm120 numbers —
consumer FP8 tensor-core rates differ and prove nothing about sm90.

### Kill / proceed criteria (exact)

| outcome | verdict |
|---|---|
| Arm 3 or 4 composite (quantize+GEMM, all-3-GEMM weighted by local profile: fwd+dx+dw GEMM shares) ≥1.30x bf16 wall **and** B3 flat **and** G2 ≤0.10% | Adopt that arm via `core/caps.py` sm90 binding; candidate B deleted from plan |
| Speed passes, B3 grows with K | Custom kernel (candidate B) is the only path; re-scope 3-5 c before any adoption claim |
| Best composite <1.30x bf16 on production shapes | **Stop.** Ship sm90 = bf16 dense (dispatch table §4, row 3 for sm90 too); FP8 revisited only if non-GEMM wall (55%) falls enough to raise the ceiling |
| G2 >0.25% or G3 divergence | Kill arm regardless of speed (speed never buys parity, MTS-H100 §0) |
| Arm 3 refuses blockwise shapes | Record verbatim; arm 3 deleted, no silent fallback to per-tensor |

Ceiling honesty: even a perfect 2x GEMM caps step-time gain near ~1.5x
while non-GEMM is 55% (LOCAL profile). The probe's 1.30x bar is set
against the *GEMM-composite*, not the step; the step-level claim, if any,
comes from a same-window 200-step tok/s run after G3.

## 7. Spec sheet (one-page summary)

| item | spec |
|---|---|
| Format | E4M3 everywhere; no E5M2, no E5M6 (v1) |
| Fprop grouping | act 1x128 along K, online amax/448; weight codes exact; `s[n]` epilogue |
| Dgrad grouping | grad 1x128 along N, `s[n]` folded pre-quant; weight pack exact. **128x128 on grads forbidden (divergence)** |
| Wgrad grouping | both operands 128x1 along M; x requantized along M from bf16 cache v1 (or fp8 cache if L1 passes); output fp32; scale-grad dense identity retained |
| Promotion | FP32 on CUDA cores every N_C=128 MMA elements (4 WGMMAs), two-warpgroup overlap; B3 verifies presence |
| Islands | embed/head/gating/norms/attention BF16/FP32; masters fp32 (existing), AdamW8bit unchanged |
| Cache | FP8 codes + 1x128 fp32 scales per activation (~1.06 B/elem), shared gate/up via existing weakref pack cache |
| Dispatch | `core/caps.py` startup-only; sm90a->fp8, sm120->nvfp4, sm100/other->bf16; fp4-on-sm90 = loud refuse; journaled binding |
| Gates | G1 ≤0.5% & flat vs K; G2 ≤0.10% rel CE (≤0.25% ceiling); G3 <0.25% rel & ΔBPB≤0.02 @200 steps |
| Probe | B1 census, B2 5 arms × prod+stress shapes, B3 promotion curve, L1 G2+G3; kill criteria §6 |
| Cost if custom kernel needed | 3-5 c (candidate B) + probe; DeepGEMM/torch path ~1-2 c binding work |

## Unverified / absent

- Whether shipped DeepGEMM sm90 kernels or `torch._scaled_mm` promote at
  N_C=128 internally: UNKNOWN (B3 resolves).
- Whether `torch._scaled_mm` accepts blockwise act scales on sm90:
  UNKNOWN (B2 arm 3 resolves).
- H100 die at MTS (SXM/PCIe/MIG, duty): UNKNOWN (MTS-H100 Gate 0 T1/T3).
- DeepGEMM 1550 TFLOPS conditions: README news line only, PRs not fetched.
- E4M3 STE gradient noise interacting with AdamW8bit stochastic rounding
  at our scale: UNKNOWN (G3 covers).
- Our production Linear shape set: read from config at probe time (not
  enumerated here to avoid stale numbers).

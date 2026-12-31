# Sparse 35B: ~3B active, native multimodal, ternary export, one RTX 5070 Ti

**Date:** 2026-12-12. Design doc + arithmetic only (no training, no downloads).
Labels throughout: **MEASURED** (repo anchor or command this session), **DECISION**
(owner/this-doc choice where evidence is absent), **ESTIMATE** (arithmetic from
measured inputs under a stated assumption), **EXTRAPOLATED** (literature/ladder
projection, not a measurement).

## 0. Verdict

| question | verdict | number |
|---|---|---|
| Monolithic joint training of all 35B on the 16GB card | **NOT feasible** | 259.1 GiB static (8 B/param, as-configured) vs 14.9 GiB usable = **17.4× over** (§4) |
| Monolithic optimizer state in host RAM | **NOT feasible** | 194.3 GiB (6 B/param, no EMA) vs 62.7 GiB total host RAM = 3.1× over (§4) |
| Staged training (dense skeleton → per-expert shards → router/core joint) | **Feasible in VRAM at every stage** | worst stage 10.7 GiB of 14.9 GiB (§5) |
| Staged wall-clock to 20B unique tokens (42.2B passes) | **~10–11 months** | 301 d at median rate, 331 d sustained (§5) |
| 100B passes / Chinchilla-on-total (700B) | **2.2 years / 13.7 years** | effectively never for 700B (§5) |
| Inference | feasible with paging, latency-bound when cold | ≤10–40 tok/s cold-paged ceiling, ~150 tok/s batch-1 bandwidth ceiling if resident (**ESTIMATE**, §3) |
| Intelligence-per-byte vs ladder rungs | **loses on every export-byte denominator** | 0.17 vs 8.8 (600M rung) per export GB at equal BPB (§7) |

Plain statement: **full joint training of 35B on one GPU is NOT feasible. Staged
training is feasible, at a wall-clock of roughly a year for the reference budget.**
The 35B size buys absolute capability per token-FLOP, not bytes-per-quality; see §7
for the conflict with the owner's density metric, which is a DECISION point, not
a calculation error.

## 1. Anchor verification (recomputed, not trusted)

| anchor | value used | source |
|---|---|---|
| Effective training rate | **29.10 TFLOP/s median** (6·N·25,343.9 tok/s, steps >1000); whole-run sustained 23,185/25,344 = 91.5% of median | MEASURED, `SCALING-LADDER.md §1` |
| Rate precision | 29.10 was measured **with nvfp4 forward** (`lowbit_mode="nvfp4"`, `configs/train138m.toml:30`). `production.toml:23-26` calls nvfp4 "an explicit throughput arm only". A bf16-forward rate is **not measured** anywhere in the ladder | MEASURED config facts |
| Training bytes/param, as-configured | weights bf16 2 + grads bf16 2 + Adam-8bit m/v 2 + bf16 EMA shadow 2 = **8 B/param** | MEASURED accounting, `SCALING-LADDER.md §3` |
| Live ckpt on disk | 6.012 B/param; stripped init 4.001 B/param (brief's "4.0" is the stripped file, not the live one) | MEASURED, `SCALING-LADDER.md §1` |
| Export bits | 2.1667 bits/param = (11×2 + 1×4)/12 at 12 layers; applied by brief formula in §3 | MEASURED formula, `SCALING-LADDER.md §4` |
| VRAM overhead residual | 1.62 GiB (measured peak 3.045 GiB − static at 191M), held constant below | MEASURED, `SCALING-LADDER.md §3` |
| Usable VRAM, 16GB card | 14.9 GiB | MEASURED-ish (`SCALING-LADDER.md §3`); card this session: RTX 5070 Ti, 16,303 MiB (`nvidia-smi`) |
| Host RAM | 65,717,840 kB = **62.7 GiB total**; MemAvailable 19.4 GB and SwapFree 14.8 GB at measurement (machine under load) | MEASURED, `/proc/meminfo` this session |
| Vision encoder | 1,989,376 params at d=768 (primary form), 1024 tok/img at 512×512 patch16 | MEASURED instantiation, `NATIVE-MULTIMODAL.md §3.2` |
| KV window / KDA state (191M geometry) | window 8192 = 16 MiB; KDA fp32 state 1.5 MiB at 12 heads; KV 2048 B/tok over 4 GQA layers | MEASURED arithmetic, `NATIVE-MULTIMODAL.md §5` |
| Ternary parity | parity shown only at ≥1.3B params / 100B tokens; <600M pays +0.23–0.33 nats even at 100–300B tokens | MEASURED citations, `TERNARY-COST.md:24-30`, `BEST-DATA.md:127-128` |
| Router history | 1-expert router is inert: softmax over 1 element, output bit-identical after `router.weight ~ N(0,10²)`, grad exactly 0 in 12/12 blocks. Only multi-expert measurement in repo: 16 experts top-2 = −0.0011 BPB for ×1.5–2 step time, classified a loss at 191M scale | MEASURED, `ROUTER-INERT.md:12-32,61-71` |
| MoR (alternative) | `FRONTIER-IDEAS.md §11`: MoR ranked #1 ADOPT — loops + per-token recursion router, KV-sharing; isoFLOP Pareto win at 135M–1.7B. Sharing *shrinks* export instead of growing it | VERIFIED literature (paper table), cited in §8 gate |

## 2. Geometry (DECISION)

Scaling the measured 191M ratios (FFN 88.8% of params, attn 9.0%, factored embed
2.2%; `ROUTER-INERT.md:46-54`) to the target, keeping measured widths where they
exist (`n_kv_heads=2`, `head_dim=64`, `c_lat=64`, `kda_chunk=64`,
pattern `["kda","kda","gqa"]`):

| choice | value | basis |
|---|---|---|
| layers L | 33 (22 KDA + 11 GQA) | DECISION: multiple of 3 for the measured pattern |
| d_model / expert d_ffn | 1536 / 6144 | DECISION: 4× width; per-layer SwiGLU = 3·1536·6144 = 28,311,552 (same formula as measured 191M) |
| attn params/layer | 5,720,293 | ESTIMATE: measured 191M attn/layer 1,430,073 (`17,160,879/12`) scaled by (1536/768)² |
| embed | 65536×128 + 128×1536 = 8,585,216 | formula measured at 32k vocab (`ROUTER-INERT.md:53`), vocab 64k per `NATIVE-MULTIMODAL.md §1.3` |
| experts E, top-k | 36 per layer, k=2 | DECISION |
| heads | 12 query heads, head_dim 64 (unchanged from 191M) | DECISION (latent widths in this stack are not d_model/head_dim; if heads scale to 24, KDA state doubles — still rounding, §3) |

Param accounting (arithmetic):

```
shared FFN   = 33 × 28,311,552                      =   934.3M
attention    = 33 × 5,720,293                       =   188.8M
embed+router+vision encoder*                       =    12.6M
core (always resident, always executed)             = 1,135.6M  ≈ 1.14B
one expert column (all 33 layers)                   =   934.3M
total   = core + 36 × expert column                 = 34.77B    (~35B ✓)
active  = core + 2 × expert column                  =  3.004B    (~3B ✓)
```

*Vision encoder at d=1536: 196,608 + 16,384 + 2×789,760 + 256 + 256×1536
= 2,185,984 (mixer layers unchanged from the measured d=768 form; only the out
projection scales). Expert FFN count total: 33×36 = 1,188.

## 3. Storage and inference

### 3.1 Export size

`MB = N × bits/8 / 1e6`. Brief-specified 2.1667 bits (12-layer formula); the
geometry-honest average at L=33 (one int4 block of 33) is (32×2+4)/33 = 2.0625.
Both shown; neither is a byte-exact file prediction (ladder §4 caveat applies:
embedding factored at 2 bits, block-0 int4 share, encoder int4 projections per
`NATIVE-MULTIMODAL.md §8.3`).

| item | params | @2.1667 bits (brief) | @2.0625 bits (L=33 honest) | @pure 2-bit |
|---|---:|---:|---:|---:|
| **total export** | 34.77B | **9,417 MB** | 8,964 MB | 8,692 MB |
| core (resident) | 1.136B | 307.6 MB | 292.8 MB | 283.9 MB |
| active path / token | 3.004B | 813.7 MB | 774.5 MB | 751.1 MB |
| one expert FFN (1 layer) | 28.31M | 7.67 MB | 7.30 MB | 7.08 MB |
| one expert column (33 layers) | 934.3M | 253.0 MB | 240.9 MB | 233.6 MB |
| active experts / token (cold load) | 1.869B | 506.1 MB | 481.7 MB | 467.1 MB |

On disk: 9.42 GB total (brief bits). Host RAM can hold the whole ternary file
(62.7 GiB total) when the training host is idle; at measurement time only
19.4 GB was available, so the design must also work memory-mapped from NVMe.

### 3.2 Inference VRAM: resident vs paged (DECISION design)

- **Shared core always resident.** bf16 working set 1.136B×2 B = 2.27 GB
  (2.12 GiB), or ternary-packed 307.6 MB if kernels ever read packed directly
  (they do not today; `NATIVE-MULTIMODAL.md §5.1` — dequantised working set is
  the honest number).
- **Experts paged.** Ternary on NVMe/host RAM; LRU GPU cache of dequantised
  expert FFNs. An 8 GiB bf16 cache holds 8×2³⁰/2/28,311,552 = **152 expert
  FFNs ≈ 4.6 expert columns**. Per token the router touches 66 expert FFNs
  (2×33 layers); cache usefulness depends entirely on routing locality across
  consecutive tokens (ESTIMATE assumption below).
- **KV + KDA.** KV/token = 11 GQA layers × 2(K,V) × 2 heads × 64 × 2 B = 5,632 B.
  Window 8192 (primary, `NATIVE-MULTIMODAL.md §5.3`) = **46.1 MB (44 MiB)**;
  window 4096 fallback = 22 MiB. KDA state fp32 = 22 layers × 12×64×64×4 B
  = **4.33 MB** (8.65 MB if heads scale to 24). Full 4M KV at this geometry
  would be 5,632×4,000,000 = 22.5 GB — **does not fit** (at 191M it did), so
  windowing is mandatory, and the 4M RoPE table trap scales to 11.26 GB fp32:
  never materialise it (chunk-relative RoPE, as decided in the multimodal doc).
- Resident total (core bf16 + KV window + KDA, no experts): ≈ **2.16 GiB**.
  Everything else is expert cache, budgeted ≤8 GiB.

### 3.3 Decode tok/s (all ESTIMATE — no inference rate is measured in the anchors)

FLOPs/token (forward) `F = 2·N_active + 2·(GQA layers)·W·d_model`
= 2×3.004e9 + 2×11×8192×1536 = 6.01 GFLOP + 0.55 GFLOP window attention
(9.2% of linear) = **6.56 GFLOP/token**.

| scenario | assumption | ceiling |
|---|---|---:|
| compute, fp4-forward rate | 29.1 TFLOP/s (measured *training* rate, used as an upper-bound proxy) | 29.1e12/6.56e9 = **4,435 tok/s** |
| compute, bf16 forward | 14.55 TFLOP/s = 29.1/2 (**ESTIMATE** factor; Blackwell fp4:bf16 peak ratio is not measured in-repo) | **2,217 tok/s** |
| batch-1 bandwidth, bf16 weights resident | active weight read 3.004B×2 B = 6.01 GB/token at 896 GB/s (**ESTIMATE** spec-sheet HBM bandwidth, unmeasured here) | **149 tok/s** |
| batch-1, ternary packed read (hypothetical kernels) | 813.7 MB/token at same bandwidth | 1,101 tok/s |
| cold paging, every token loads its experts | 506.1 MB/token from NVMe at 5 GB/s (**ESTIMATE**) / from host RAM over PCIe at 20 GB/s (**ESTIMATE**) | **≤10 tok/s / ≤40 tok/s** |
| paged, 90% cache hit (ESTIMATE: domain-stable generation, same expert pair for long spans) | 50.6 MB/token effective from RAM | ≤395 tok/s before compute/bandwidth binds |

Batch decode amortises expert loads across grouped tokens and moves the binding
constraint back to the compute/bandwidth rows. Cold single-stream decode is
paging-bound, full stop.

## 4. Monolithic training feasibility (the honest no)

Static bytes (ladder accounting, §1): **8 B/param as-configured** (bf16 weights
2 + bf16 grads 2 + Adam-8bit states 2 + bf16 EMA shadow 2), 6 B/param without EMA.

| accounting | 34.77B params | vs 14.9 GiB usable VRAM | vs 62.7 GiB host RAM |
|---|---:|---:|---:|
| 8 B/param (as-configured) | 278.2 GB = **259.1 GiB** | **17.4× over** | 4.13× total RAM |
| 6 B/param (no EMA) | 208.6 GB = 194.3 GiB | 13.0× over | 3.10× total RAM |
| bf16 weights alone (inference-style) | 69.5 GB = 64.8 GiB | 4.3× over | exceeds RAM |

Even offloading every optimizer/gradient byte to host RAM fails: 194.3 GiB of
state vs 62.7 GiB RAM + 14.8 GB free swap. Checkpoint disk alone would be
209.0 GB per live checkpoint at the measured 6.01 B/param (139 GB stripped).
**Verdict: monolithic joint training of 35B on this machine is NOT feasible —
not close, by an order of magnitude, on either memory.** Adam-8bit is already
the cheap option in the ladder accounting; fp32 master weights would be worse.

## 5. Staged training protocol (DECISION — the feasible path)

Rate used throughout: tok/s = 29.10e12 / (6·N_active) at the measured
fp4-forward median. At N_active = 3.004B: **1,614 tok/s = 139.5M tok/day**
(1,477 tok/s sustained at the measured 91.5% whole-run factor). All hours below
are median-rate; multiply by 1.093 for sustained. Frozen-param stages still pay
near-full forward+backward FLOPs (activations need gradients), so the same
1,614 tok/s is used with an ESTIMATE ±30% band.

### Stage A — dense skeleton (train everything, densely)

- **What:** a dense 3.004B model with the eventual active-path shape: core
  (attn + shared FFN d_ffn=6144 + embed + vision encoder) + one routed-dense
  FFN at d_ffn=12288 (the width of 2 active expert slots). All params trainable.
- **VRAM:** 3.004B × 8 B/param = 24.0 GB = 22.4 GiB + 1.62 GiB overhead —
  **does not fit as-configured** (24.0 GiB > 14.9). Without EMA (6 B/param):
  16.8 GiB — still over. **DECISION:** Stage A either (a) drops EMA and shards
  grads, or (b) trains the 2.07B variant (shared + one 6144 routed FFN,
  6 B/param = 11.6 GiB + overhead = fits) and accepts a narrower skeleton.
  Option (b) is the recommended default: 2,343 tok/s at N=2.07B. The table
  below costs the full 3.004B skeleton per the brief's example; halve the
  hours for option (b) at its own rate.
- **Budget/wall (full skeleton):** 20B tokens = 20e9/1614 = 3,441 h = **143 d**
  (157 d sustained). 12B tokens = 86 d. This stage alone exceeds the entire
  600M ladder rung's wall (17.2 d bare) by 5–8×.
- **Upcycling (DECISION, gated):** each expert-column initialises from the
  routed-dense FFN (slice halves for d_ffn=12288, or the single routed FFN for
  option (b)), plus small symmetry-breaking noise. Gate before Stage B spend:
  BPB delta at the dense→sparse switch measured on heldout; if the switch
  costs more than the router phase can repay, stop here (the dense skeleton
  is itself a shippable 2–3B model).

### Stage B — expert spawning by shards (core frozen)

- **What trains:** one expert **column** at a time (33 FFNs, 934.3M params),
  on its pre-assigned token cluster (domain/modality clusters fixed *before*
  any learned router exists — see the symmetry argument in §8, risk 1).
  Frozen: core, all other experts, router.
- **VRAM arithmetic (1-column shard, no EMA in shard phase — DECISION):**
  frozen core bf16 resident 2.27 GB + shard trainable 934.3M×6 B
  (weights 2 + grads 2 + Adam-8bit 2) = 5.61 GB + frozen partner-expert slot
  bf16 1.87 GB (the second top-k slot, from another shard) + 1.62 GiB overhead
  = **10.70 GiB of 14.9 — fits.** A 2-column shard reaches 14.18 GiB (fits on
  paper, 0.7 GiB margin — rejected until overhead is measured at this shape).
  A "6 experts/layer" shard = 5.61B trainable × 6 B = 33.6 GB alone — rejected.
- **Tokens/expert:** reference budget 20B Stage-B passes ÷ 36 shards = **556M
  tokens per expert**, 4.0 days per shard at 1,614 tok/s. For contrast, joint
  balanced top-2 routing would give each expert only 2/36 × 139.5M = **7.7M
  tokens/expert/day** — the shard scheme concentrates a day of training into
  each expert's window, at the cost of sequential forgetting (§8).
- **Wall:** 20B passes = **143 d** (157 sustained), same FLOPs/token as Stage A.

### Stage C — router + core joint fine-tune (experts frozen)

- **What trains:** router (1.82M params) + core (1.136B) at low LR (DECISION:
  0.1× Stage-A final LR). Router targets: the Stage-B cluster assignments
  (distillation) + load-balancing auxiliary loss. Experts frozen, paged
  ternary (506 MB active set).
- **VRAM:** core trainable 1.136B×8 B = 9.09 GB + active experts ternary
  0.51 GB + overhead 1.62 GiB = **10.55 GiB — fits.** (bf16-transient experts:
  13.56 GiB — also fits, slower paging path.)
- **Budget/wall:** 2B tokens = **14.3 d**. Router-only distillation could run
  cheaper per token only if experts+core forward were frozen-end-to-end; it is
  not cheaper in FLOPs (forward dominates), so no separate cheap phase is claimed.

### Stage D — agent SFT (core + router; experts frozen)

- **What trains:** core + router on agent/chat data, full active path in the
  forward sense (top-2 experts execute, paged). **DECISION:** expert weights
  stay frozen; optional per-shard expert SFT passes reuse the Stage-B VRAM
  envelope. SFT with all 35B trainable needs the §4 optimizer footprint
  (194–259 GiB) — **not feasible**, and offloading to a host with 19.4 GB
  available RAM is a swap-death sentence.
- **Budget/wall:** 0.2B tokens ≈ **1.4 d**.

### Totals

| budget (passes) | Stage A | Stage B | Stage C+D | total @1,614 tok/s |
|---|---:|---:|---:|---:|
| reference: 20B unique (A20+B20+C2+D0.2) | 143 d | 143 d | 16 d | **301 d (331 sustained)** |
| 100B passes (scaled) | — | — | — | **717 d (784 sustained)** |
| 60B passes (= 20×active, Chinchilla-on-active) | — | — | — | 430 d, one stage-equivalent |
| 700B passes (= 20×total, Chinchilla-on-total) | — | — | — | 5,019 d = 13.7 y — **never** |

Per-stage VRAM fits; the calendar is the binding constraint. A cheaper
DECISION variant (12B A + 12B B) halves the reference wall to ~175 d and gives
each expert 333M tokens. Note passes ≠ unique tokens: Stage B re-sees Stage-A
data through frozen-core eyes; unique-token supply is §6/#5's problem.

## 6. Multimodal in the sparse design

- **Encoder in the core, always resident** (DECISION, per brief): the measured
  native patch encoder (`NATIVE-MULTIMODAL.md §3.2`), scaled to d=1536 =
  2,185,984 params; ternary ≈0.59 MB, bf16 4.37 MB. Trained in Stages A/C/D
  with the core (int4 patch/out projections per the doc's §8.3 DECISION).
- **Image tokens route through the same experts.** 1024 patch tokens per
  512×512 image are ordinary stream positions (`NATIVE-MULTIMODAL.md §2/§4`);
  router input gets a modality flag feature (DECISION: one-hot appended to the
  router's input) so image clusters can claim dedicated experts. Specialist
  experts by modality/domain are *possible* exactly because Stage-B clusters
  are pre-assigned — image-cluster shards vs text-domain shards.
- **Token budget share (DECISION from anchors):** BEST-DATA text shares
  web+math 72% / code 18% / chat 6% / agent 4% (MEASURED,
  `SCALING-LADDER.md §6`). Image share 6% of tokens per `NATIVE-MULTIMODAL.md
  §5.5` (24% of 4096-windows mixed), carved from web+math: effective
  web+math 66% / code 18% / chat 6% / agent 4% / image 6%. At 20B tokens that
  is 1.2B image tokens = **1.17M images**; rendered at the measured 39.6 img/s
  (PIL, `NATIVE-MULTIMODAL.md §10`) ≈ 8.2 h single-process — render is not the
  bottleneck; natural-image diversity is (owned: ~38 files). Multimodal
  windows at seq 4096 add ~+6% FLOPs/token at 191M geometry (ESTIMATE transfer;
  remeasure at L=33).

## 7. Intelligence-per-byte accounting

Density metric (ladder definition): `1 / (BPB × export GB)`, higher is better.
Ladder projections (EXTRAPOLATED central, α=0.34): 191M 22.2, 350M 13.7,
600M 8.8, 1.0B 5.8, 1.3B 4.6 per export GB (`SCALING-LADDER.md §5`).

For the sparse model no BPB is projected — there is no anchor for sparse
quality at this scale in this repo (the only MoE measurement is *negative*,
§1). Scenario table at ladder-reference BPB values (ILLUSTRATIVE, EXTRAPOLATED):

| assumed BPB | per total-export GB (9.42 GB) | per active-path GB (0.814 GB) | per core GB (0.308 GB) |
|---|---:|---:|---:|
| 0.612 (= ladder 1.3B central) | **0.17** | 2.01 | 5.3 |
| 0.65 | 0.16 | 1.89 | 5.0 |
| 0.70 (= ladder 600M central) | 0.15 | 1.76 | 4.6 |

Reading: even at BPB parity with the 1.3B rung, per-export-GB density is
**27× worse than 600M (8.8) and 130× worse than 191M (22.2)**; per-active-GB
it is still 4.4× worse than 600M. To match 600M's 8.8 per total GB, the sparse
model would need BPB = 1/(8.8×9.417) = **0.012** — impossible. **The 35B-total
design is anti-density by construction**: 96.7% of its params (and export
bytes) sit in paged experts that earn quality per-FLOP, not per-byte. What it
does maximise is (a) capability per active FLOP/token (35B of knowledge behind
3B of per-token compute) and (b) knowledge per *resident* byte at inference
time if cache hits are high. If the owner's binding metric is truly
intelligence-per-export-byte, the ladder's own recommendation (600M dense,
§7 of SCALING-LADDER) dominates this design — DECISION required.

"Fraction of knowledge in paged experts": 96.7% of params/export bytes are
routed experts; 62.2% of per-token active params are experts. Params are the
only proxy available; knowledge fraction is not measurable from anchors.

Ternary caveat compounding this: parity is cited at ≥1.3B params **and 100B
tokens** for a dense model. Each expert column here sees 333–556M tokens in
the reference budgets — three orders below the parity token count for its
934M params (≈0.4–0.6 tok/param vs Chinchilla-on-active 20). The ternary tax
on shard-trained experts is **unmeasured and plausibly large** (ESTIMATE from
the <600M +0.23–0.33 nats band); it is not absorbed by any anchor.

## 8. Risks, ranked

1. **Router collapse / identical-copy symmetry (top risk).** Measured history:
   the repo's only router at 1 expert was exactly inert (grad 0, 12/12 blocks),
   and its only multi-expert arm lost (−0.0011 BPB, ×1.7 time). Structural
   version here: experts upcycled as identical copies give the router *no
   signal* — routing among identical functions is invisible to the loss, so a
   router trained before shard specialisation learns only the load-balance
   term and collapses to uniform/arbitrary. Mitigation is ordering, not hope:
   cluster-assigned shard training first (breaks symmetry with data), router
   distillation second, with the repo's own gates: router grad norm > 0,
   output changes under router randomisation (`ROUTER-INERT.md §4` test
   pattern), chosen-expert distribution non-degenerate. **Gate:** a ≤1 GPU-h
   MoR/MoE contrast test (`FRONTIER-IDEAS.md §11` cheapest test) before any
   Stage-B spend; MoR is the ranked-#1 alternative and shrinks export instead.
2. **Expert forgetting across 36 sequential shards.** Each expert trains 4.0 d
   then freezes while 35 later shards and Stage C move the core under it
   (core is frozen during B, so drift is bounded there, but Stage C/D core
   moves invalidate early experts' specialisation). Mitigation: revisit
   passes (costs wall linearly) or accept and measure BPB per shard-age.
3. **Ternary tax per expert** (§7): 0.4–0.6 tok/param per expert vs the
   100B-token parity regime. Mitigation: keep experts bf16-exported initially
   (export grows: routed bf16 = 33.6B×2 B = 67 GB — kills the byte story) or
   measure per-expert quantisation delta at the Stage-B gate.
4. **Paging latency at inference.** Cold cost 506 MB/token of expert loads;
   ≤10 tok/s from NVMe (**ESTIMATE** bandwidth). Mitigation: batch grouped
   decode, RAM-resident ternary (9.42 GB fits an idle host), cache-hit
   measurement gate on real routing traces before any serving claim.
5. **Data supply for specialisation.** Balanced 36 clusters need ≥333M
   tokens/cluster (12B variant) — web/code pools are 50–300× sufficient
   (`SCALING-LADDER.md §6`), but chat (~0.5B pool) and agent (≤4 epochs of
   gate-kept generations; measured keep rates 3–19%) cannot fill several
   dedicated clusters without repetition. DECISION: small domains share
   clusters; never backfill with epoch-2 (ladder rule). Natural images:
   ~38 owned files vs 1.17M images budgeted — rendered domain only until the
   OCR gate passes (`NATIVE-MULTIMODAL.md §10`).
6. **Optimizer RAM in joint phases.** Stage C fits VRAM only because experts
   are frozen (§5). Any "just fine-tune everything" step re-enters §4
   territory (194–259 GiB). Host RAM available was 19.4 GB at measurement;
   CPU-offload plans must re-measure MemAvailable on an idle host first.

## 9. Assumptions and reproducibility

- All section-2/3/5 arithmetic recomputed this session from: ladder §1/§3/§4
  anchors, `configs/train138m.toml` + `production.toml` shapes, `ROUTER-INERT.md`
  param split, `NATIVE-MULTIMODAL.md` encoder/KV/window sections, `BEST-DATA.md`
  shares, `TERNARY-COST.md` parity rows, `/proc/meminfo`, `nvidia-smi`.
- Held assumptions, each labelled where used: attn/layer ∝ d² scaling; 1.62 GiB
  overhead constant across shapes; 29.10 TFLOP/s constant across sizes and
  stages (ladder's own ±10% caveat applies, plus frozen-stage ±30% ESTIMATE);
  NVMe 5 GB/s / PCIe 20 GB/s / HBM 896 GB/s / fp4:bf16 = 2× (all ESTIMATE,
  unmeasured here — remeasure before quoting tok/s externally).
- No training run, download, or commit was made for this doc.

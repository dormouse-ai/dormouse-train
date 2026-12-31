# Paged / offloaded exact attention at 4M vs window+gist (R35)

Date: 2026-12-13. Arithmetic + measured bandwidths. No `src/` edits, no GPU
training. Inputs: `research/INFINITE-CONTEXT.md` (block-sparse design, gates),
`research/GQA-SHARP.md` (real-GQA sharpness rerun), `configs/train138m.toml`
(191M model), `research/NATIVE-MULTIMODAL.md` §5.3 (window costing).
Numbers tagged MEASURED are from commands run here; vendor specs are labelled
SPEC; everything else is arithmetic from those inputs.

## 0. Verdict

**Exact paged attention at 4M eliminates the sparse-attention approximation
error by construction, and it fits in VRAM at batch 1. The cost is entirely in
decode bandwidth and prefill FLOPs, and both are large but not absurd.**

- Resident bf16 KV (8.59 GB): decode ceiling 81 tok/s on the RTX 5070 Ti
  (measured 729 GB/s), 43 tok/s on the 5060 Ti. Batch 2 does not fit in bf16.
- Resident fp8 KV (4.29 GB): 155 / 82 tok/s ceilings, batch 2 fits, but fp8
  breaks the "error 0" construction (see §6).
- Host-RAM offload over PCIe (~15 GB/s measured): 1.7 tok/s bf16, 3.5 fp8.
  NVMe offload: 0.6 / 1.2 tok/s. Offload buys capacity, not speed, and at 4M
  capacity is not the binding constraint on a 16 GB card.
- Prefill is the hard wall: exact causal attention at 4M is 108 PFLOP, 67x
  the entire linear-model compute (1.6 PFLOP). At 25-50 TFLOP/s effective
  that is 36-72 minutes for one 4M prefill, vs ~12 s of windowed (W=8192)
  attention on top of ~46 s linear.
- Window+gist (current primary): decode reads 16.8 MB of KV per token, so
  decode is weight-bound (~0.4 GB/token), not KV-bound. Prefill stays linear.

So the honest framing: exact paged attention trades a measured output error
(relerr 0.03-0.53 per GQA layer at <=10% scan, GQA-SHARP §4) for a 10-50x
decode slowdown and a 40-70x prefill slowdown, in exchange for zero error
against the full-attention reference. Whether that trade is worth it depends
on the workload (§7 decision matrix), not on any kernel cleverness:
paging, FlexAttention, and ring tiling do not change the bytes-read or FLOP
counts below. They change where KV lives and how it is addressed.

One honesty gate that exactness does not remove: "error 0" is relative to
full attention under a chosen RoPE continuation. Past 4096 tokens every
continuation is untrained extrapolation (GQA-SHARP §5, NATIVE-MULTIMODAL
§5.2). Exact computes the extrapolated reference exactly; it does not make
distances >4096 correct.

## 1. What the three mechanisms actually do (orthogonal knobs)

Conflating these is how "paged exact attention" gets oversold. They are
independent choices:

| knob | mechanism | what it changes | what it does not change |
|---|---|---|---|
| placement | vLLM-style paging (block table, block=16 tok) | allocation: no fragmentation, KV can live anywhere with a block map; table at 4M = 262,144 blocks x 4 B = 1.0 MB/layer | bytes read per decode token (every KV block is still read every token at batch 1) |
| tiling | FlashAttention / FlexAttention kernels | workspace: no [seq,seq] materialization; FlexAttention adds compiled block masks + `score_mod` | FLOPs and KV bytes; FlexAttention with an all-ones mask is exact and costs the same as FA2 |
| distribution | ring attention / block spilling | placement across devices or chunked streaming with overlap | total FLOPs; on PCIe-only consumer cards (no NVLink) the ring exchange runs at ~15 GB/s measured H2D, slower than resident reads |

Specifically for this stack:

- **PagedAttention (vLLM)** solves internal fragmentation (waste <0.1% at
  4M with block 16) and enables sharing/copy-on-write for batched serving.
  At batch 1, single sequence, it is pure addressing overhead vs a flat
  buffer, correct, cheap, and not a speed feature.
- **FlexAttention** (USE in torch SDPA path) is the natural fit *if* exact
  attention ships: one kernel handles window+mask variants via block_mask,
  no [4M] score slab ever exists (an eager slab would be 4 layers x
  12 heads x 4M x 4M x 2 B, absurd; tiling is mandatory, not optional).
- **Ring / spilling** matters for training-style chunked prefill across the
  two local cards. For decode batch 1 there is one query per step; a ring
  degenerates to streaming KV chunks through one GPU, bounded by the link,
  not by compute. It loses to resident KV on every row of §4.

## 2. Measured hardware (this box, 2026-12-13)

| resource | RTX 5070 Ti (GPU0) | RTX 5060 Ti (GPU1) | source |
|---|---|---|---|
| VRAM | 16,303 MiB | 16,311 MiB | `nvidia-smi` MEASURED |
| D2D bandwidth | 729 GB/s | 383 GB/s | MEASURED (2x2.15 GB copy x10) |
| bandwidth SPEC | 896 GB/s (GDDR7 28 Gbps x 256-bit) | 448 GB/s (GDDR7 28 Gbps x 128-bit) | SPEC; measured = 81% / 85% of spec |
| PCIe H2D (pinned) | 14.9 GB/s | 14.8 GB/s | MEASURED (1 GiB x5) |
| PCIe D2H (pinned) | 12.3 GB/s | n/m | MEASURED |
| BF16 matmul 8192^3 | 48.8 TFLOP/s | 50.9 TFLOP/s | MEASURED (dense, no sparsity) |

Host: Xeon E5-2640 v4, 20 threads @ 2.40 GHz; RAM 62 GB (48 GB available at
probe time); host memcpy 18.9 GB/s single-thread; disks: 1.8 TB SATA +
465 GB NVMe. The ~15 GB/s PCIe figure (vs ~25 achievable on Gen4 x16) is the
measured link on this chipset and is what offload arithmetic below uses. It
is the single most decision-relevant number in this report after the KV size.

Model constants (MEASURED shapes, `configs/train138m.toml:18-28`,
`research/INFINITE-CONTEXT.md` §1): 12 layers, pattern kda,kda,gqa tiled,
4 GQA layers (2,5,8,11), d_model 768, 2 kv heads, head_dim 64, 191.35M
params.

KV bytes per token, all GQA layers: 4 layers x 2 (K+V) x 2 kv-heads x 64
x 2 B (bf16) = **2048 B/token bf16, 1024 B/token fp8**. KDA state: 1.5 MiB
constant at any T. Weights bf16 working set: 191.35M x 2 B = 0.38 GB
(~0.40 GB with activations/workspace padding, NATIVE-MULTIMODAL §5.1).

## 3. Memory arithmetic at T = 4M (arithmetic)

T = 4,194,304 tokens.

| tier | bf16 KV | fp8 KV | fits 16 GB VRAM (b1)? | fits host RAM (62 GB)? |
|---|---:|---:|---|---|
| full 4M KV | 8.59 GB (8.00 GiB) | 4.29 GB | yes: 8.59+0.40+workspace ≈ 9.3 GB | trivially |
| full 4M KV, batch 2 | 17.2 GB | 8.59 GB | bf16 **no** (KV alone > card); fp8 yes (≈9.3 GB) | n/a |
| window 8192 ring | 16.8 MB | 8.4 MB | yes, negligible |, |
| block index (mean+max, §INFINITE-CONTEXT §3) | 122 MiB | 122 MiB | RAM-resident anyway | yes |

Conclusions: (a) at batch 1 the entire 4M KV cache fits on either card with
~6 GB to spare, paging/offload is not needed for capacity at 4M/b1;
(b) batch ≥2 in bf16 forces fp8 KV or offload; (c) the RoPE table trap
(NATIVE-MULTIMODAL §5.2: 4.10 GB fp32 if materialized at 4M) must be avoided
by computing rotations relatively per chunk regardless of placement choice,
this is a code-path requirement, not a memory-tier choice.

Paging metadata is noise: block table 1.0 MB/layer (block 16) or 64 KB/layer
(FlexAttention block 256). Fragmentation waste at block 16 over 4M tokens is
<0.1% of KV. Nobody should choose paging for capacity at this scale; choose
it for serving flexibility (batch growth, preemption) or not at all.

## 4. Decode cost: bytes read per token is the whole story (arithmetic)

Decode at batch 1 is bandwidth-bound: every generated token must read the
entire KV past (exact) or the window (windowed), plus all weights once.
Ceilings below use measured achievable bandwidth; real kernels run at
~60-85% of the copy-bandwidth ceiling, so treat these as upper bounds.

Per-token bytes (batch 1) = KV bytes + ~0.40 GB weights.

| mode | KV read/token | total/token | 5070 Ti @729 GB/s | 5060 Ti @383 GB/s |
|---|---:|---:|---:|---:|
| exact resident, bf16 | 8.59 GB | 8.99 GB | **81 tok/s** (12.3 ms) | **43 tok/s** (23.5 ms) |
| exact resident, fp8 KV | 4.29 GB | 4.69 GB | **155 tok/s** (6.4 ms) | **82 tok/s** (12.3 ms) |
| exact host-offloaded, bf16 (PCIe 15 GB/s) | 8.59 GB | 8.59 GB streamed | **1.7 tok/s** (0.57 s) | same link: 1.7 tok/s |
| exact host-offloaded, fp8 | 4.29 GB | streamed | **3.5 tok/s** (0.29 s) | 3.5 tok/s |
| exact NVMe-offloaded, bf16 (~5 GB/s) | 8.59 GB | streamed | 0.6 tok/s (1.72 s) | 0.6 tok/s |
| exact NVMe-offloaded, fp8 | 4.29 GB | streamed | 1.2 tok/s (0.86 s) | 1.2 tok/s |
| window 8192 + gist (bf16) | 16.8 MB | 0.42 GB | weight-bound: 2240 tok/s ceiling @896 SPEC; launch-bound in practice | 950 tok/s ceiling @383 meas |
| window 4096 + gist (bf16) | 8.4 MB | 0.41 GB | same weight-bound ceiling | same |

Notes:

- Batched decode amortizes weights but not KV: per-sequence KV read is
  unchanged, so aggregate tok/s scales sublinearly. Batch 2 fp8 resident:
  aggregate ceiling stays ~155 tok/s on the 5070 Ti (2 sequences x 4.29 GB
  per 2 tokens = same GB/token), minus weight amortization gain (~8%).
- Offload with a GPU-resident hot window does not help exact decode: the
  distant 4M-8192 tokens are 99.8% of the bytes. Caching only helps if the
  access pattern is sparse, which is precisely the approximation rejected
  in GQA-SHARP. Exact + offload = stream everything, every token. There is
  no placement trick around this; it is the definition of exactness at
  batch 1.
- Window+gist decode tok/s is NOT measured here and must not be quoted from
  training rates (24-45k tok/s in configs is batched training prefill with
  backward, a different regime). The weight-bound ceiling (0.40 GB/token)
  is 730-2240 tok/s depending on card/spec-vs-measured; a 12-layer model at
  batch 1 will be launch/latency-bound well below that. Decisive probe §8
  measures it. Even at a pessimistic 200 tok/s realized, windowed decode is
  2.5-5x the exact-resident ceiling and 100x the offloaded rate.

## 5. Prefill cost: exact attention is quadratic and dominates everything (arithmetic)

Causal pairs at T=4M: T(T+1)/2 = 8.796e12. Per pair per GQA layer: QK^T +
PV = 2 x 768 MACs x 2 flops = 3072 flops; x 4 GQA layers = 12,288 flops/pair.

| term | FLOPs | at 50 TFLOP/s | at 35 TFLOP/s | at 25 TFLOP/s |
|---|---:|---:|---:|---:|
| exact attention (4M causal) | 108.1 PFLOP | 36.0 min | 51.5 min | 72.1 min |
| linear model (2·N·T, N=191.35M) | 1.61 PFLOP | 32 s | 46 s | 64 s |
| window-8192 attention | 0.42 PFLOP (422 TFLOP) | 8 s | 12 s | 17 s |

Exact attention is 67x all linear compute combined. Chunking (ring over
segments, FlexAttention blocks, flash-tiling) reduces peak memory to O(chunk)
but changes none of these FLOPs. Total prefill wall for a fresh 4M context:

- exact: ~37-73 min (dominated by attention; KV-resident required in
  pieces, a chunked exact prefill streams KV writes once, 8.59 GB total,
  trivial vs the FLOP term);
- windowed: ~1-3 min at inference rates (linear 32-64 s + window attn
  8-17 s; training-rate figures 89-167 s from NATIVE-MULTIMODAL §5.4 are
  the pessimistic bound including backward).

When can 36-72 min be acceptable? Exactly when the prefill is amortized:
offline ingestion of a fixed 4M corpus queried many times, where per-query
decode then runs at §4 rates. Interactive single-shot 4M chat cannot pay it.
Note the asymmetry: prefill cost is paid once per context; decode cost is
paid per generated token forever. A workload generating G tokens from a
4M context pays exact-prefill once + G x 12.3 ms (resident bf16) vs
windowed-prefill + G x ~1-5 ms. Break-even on quality grounds is a product
decision, not arithmetic.

Training note: exact 4M training is out of scope on this card regardless
(activations + optimizer + quadratic attention backward). Exact paged
attention is an inference-only option; training stays windowed (4096),
which is also why distances >4096 remain untrained (§0 gate).

## 6. The error side: what exactness buys, precisely (from GQA-SHARP)

Reference: full causal softmax attention over the past, same RoPE
continuation. Exact paged/Flex/ring-resident attention reproduces it to
float rounding, relerr 0 by construction. fp8 KV does not: fp8 e4m3 KV
quantization introduces relerr typically 1e-2 scale (unmeasured on this
checkpoint; must be measured before claiming any fp8 number as "exact").

Sparse window+block-selection at <=10% scan, best non-oracle per layer
(GQA-SHARP §4, MEASURED on real GQA q/k/v, 131k past):

| layer | best mass @<=10% scan (tiled/global) | relerr | oracle ceiling @10% |
|---|---:|---:|---:|
| 2 | 0.325 / 0.504 | 0.463 / 0.528 | 0.548 / 0.615 |
| 5 | 0.390 / 0.378 | 0.505 / 0.815 | 0.564 / 0.753 |
| 8 | 0.486 / 0.585 | 0.486 / 0.500 | 0.715 / 0.704 |
| 11 | 0.488 (tiled) / 0.940 (global) | 0.219 / 0.031 | 1.000 / 1.000 |

Gate (mass ≥0.99 AND relerr ≤0.01 at ≤10% scan, ≥3/4 layers): 0/4 under both
continuations. Layers 2/5/8 fail because mass is diffuse (effective
participation 255-1200 tokens over 131k past; top-64-token mass 0.46-0.62),
dilution, not selector quality; even oracle block selection fails at 36%
scan. At 4M past (32x longer) dilution only worsens: the window's share of
mass shrinks, so window+gist relerr at 4M will be at least as bad as the
131k numbers above. This is the one place where exactness gains ground as T
grows: sparse error grows with T, exact error stays 0, exact cost grows as
the §4/§5 tables.

Layer 11 is the exception that proves the rule: mass is concentrated
(participation ~1.6 tokens) but mean-pooled block scoring misses the
single-token spike (mass 0.473 @ m=32 tiled vs oracle 0.997 @ m=8). A
max-sim selector would fix layer 11 at full-scan scoring cost, i.e., it
costs what exact costs in bytes read for the scoring pass. There is no
cheap selector that captures both the diffuse layers and the spiky layer;
that is the measured content of GQA-SHARP §3.

## 7. Decision matrix

| workload | recommendation | why (section) |
|---|---|---|
| interactive chat/agent on a growing stream | window 8192 + KDA gist (current primary) | decode weight-bound, prefill linear (§4, §5); accept measured relerr, it is the trained regime's extrapolation either way |
| offline: ingest fixed 4M corpus once, many queries | exact resident bf16, batch 1 (paged addressing optional) | fits VRAM (§3); 81 tok/s decode is tolerable amortized; 36-72 min prefill paid once (§5) |
| offline, latency-sensitive decode | exact resident fp8 KV, only after measuring fp8 relerr on this checkpoint | 155 tok/s ceiling (§4) but "error 0" claim dies (§6) |
| batch ≥2 serving | fp8 resident or offload; bf16 resident impossible | §3 |
| host-RAM / NVMe offload for decode | reject for generation; OK for cold archival + exact re-prefill on demand | 1.7 / 0.6 tok/s (§4), paging buys capacity that 4M/b1 does not need |
| ring across both cards | reject for decode; possible for chunked prefill sharding only | PCIe 15 GB/s measured < resident GDDR (§1, §2) |
| FlexAttention | adopt as the exact kernel path if exact ships | all-ones block_mask = exact; no score slab; window variant free (§1) |

Hybrid that the numbers actually support: **resident-exact for the offline
long-context path, window+gist for the interactive path, same checkpoint.**
Both share the RoPE-extrapolation caveat (§0): neither has trained distances
past 4096, so the offline path additionally needs the needle-at-distance
gate before any quality claim at 4M distances.

## 8. Decisive probes (what remains unmeasured, in order)

1. **Real decode tok/s of a paged FA2/Flex kernel at 1M and 4M past, batch 1,
   both cards.** §4 ceilings assume copy-bandwidth efficiency; attention
   kernels at 1 query x 12 heads x 64 dim are launch/shape-inefficient and
   will land below ceiling, possibly far below on the 5060 Ti. This probe
   converts ceilings into numbers.
2. **Window+gist realized decode tok/s at batch 1** (the comparison
   denominator). Needed before any "Nx slower" claim in user-facing text.
3. **fp8 KV relerr on this checkpoint** (GQA-SHARP protocol, fp8-quantized
   K/V): decides whether the fp8 row of §4/§7 may be called
   near-exact or must be labelled approximate with its own error budget.
4. **Needle gate at distances 4096 / 8192 / 65536 on a trained checkpoint**
   (named in INFINITE-CONTEXT §7 and NATIVE-MULTIMODAL §5.3, still open):
   required before exact-at-4M quality claims, independent of speed.
5. **Chunked-exact prefill wall at 256k** extrapolated to 4M: validates the
   §5 FLOP model against a real FlexAttention/FA2 kernel at a size that
   fits a session. Stop criterion: if measured TFLOP/s < 15 at 256k,
   4M exact prefill exceeds 2 h and the offline path needs re-scoping.

## 9. Spec sheet (one-glance)

| quantity | value | basis |
|---|---|---|
| KV/token (4 GQA layers) | 2048 B bf16 / 1024 B fp8 | arithmetic, model shapes |
| exact KV @4M | 8.59 GB bf16 / 4.29 GB fp8 | arithmetic |
| VRAM headroom @4M b1 bf16 | ~6 GB free of 16 GB | arithmetic |
| decode ceiling, exact resident bf16 | 81 tok/s (5070 Ti) / 43 tok/s (5060 Ti) | measured BW 729/383 GB/s |
| decode ceiling, exact resident fp8 KV | 155 / 82 tok/s | measured BW |
| decode ceiling, exact host-offload bf16 | 1.7 tok/s | measured PCIe 15 GB/s |
| decode ceiling, exact NVMe bf16 | 0.6 tok/s | ~5 GB/s NVMe |
| decode ceiling, window+gist | weight-bound 0.40 GB/token (~730-2240 tok/s ceiling; realized unmeasured) | arithmetic + §8.2 gap |
| prefill attention FLOPs @4M exact | 108 PFLOP = 67x linear | arithmetic |
| prefill wall @4M exact | 36-72 min @25-50 TFLOP/s | arithmetic, measured matmul peaks 49-51 TF |
| prefill wall @4M windowed | ~1-3 min | arithmetic |
| sparse relerr to beat (131k past) | 0.03-0.53 per layer @<=10% scan | MEASURED, GQA-SHARP §4 |
| exact relerr (bf16 KV) | 0 by construction | definition vs full-attn reference |
| RoPE table @4M if materialized | 4.10 GB fp32, must compute relatively | MEASURED code shape, NATIVE-MULTIMODAL §5.2 |

## 10. Commands (evidence)

Hardware probes (this session, from `/home/sehaxe/dormouse2/train`):

```
nvidia-smi -L; nvidia-smi --query-gpu=name,memory.total,...
.venv/bin/python -c "<D2D copy bench 2x2.15GB x10; pinned H2D/D2H 1GiB x5>"   # GPU0
.venv/bin/python -c "<same, set_device(1)>"                                   # GPU1
.venv/bin/python -c "<BF16 matmul 8192^3 x10, both cards>"                    # 48.8 / 50.9 TFLOP/s
python3 -c "<host memcpy 2GiB x3>"                                            # 18.9 GB/s 1-thread
python3 -c "<all section 3-5 arithmetic above>"                               # reproducible from constants
```

Limits: decode tok/s are bandwidth ceilings, not kernel measurements (§8.1);
windowed decode realized rate unmeasured (§8.2); fp8 KV error unmeasured
(§8.3); NVMe rate assumed ~5 GB/s class-typical, not probed (offload rows
are so far below resident that no plausible NVMe number changes the verdict);
RoPE extrapolation quality at >4096 distances unmeasured for every variant
(§8.4). No `src/` files modified, nothing committed.

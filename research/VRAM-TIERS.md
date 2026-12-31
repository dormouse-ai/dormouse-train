# VRAM tiers and MTS slice counts for our training shapes

Date: 2026-12-12. Docs/arithmetic only. No code, no rentals, no commit.
Labels: **MEASURED** (repo anchor), **REPORTED-BY-OWNER**, **ESTIMATE** (stated assumption + arithmetic).

## 0. Anchors (verified in repo this session)

| anchor | value | label / source |
|---|---|---|
| MTS price | 30 BYN/day per 4GB slice | REPORTED-BY-OWNER, `NUMBERS.md:181-183`, `TOP3B.md:216-218`, `CHEAP3B.md:46,117-119` |
| MTS 8GB point / 7.5 BYN/GB/day linear | 8GB = 60 BYN/day | **brief-given only** — no repo file states it; treated as REPORTED-BY-OWNER (owner call, per brief) |
| MTS package tiers 4/5/8/10/40/80 GB vRAM | used as the tier ladder | **brief-given only** — `research/RUNBOOK*` does not exist in this repo and no repo file lists MTS packages/vCPU per tier (grep this session: 0 hits for `5GB/10GB/40GB` packages). **16/20GB tiers are not in this list** → needs in (10GB, 40GB] round UP to **40GB** throughout. Verify against the MTS rules PDF before any purchase |
| Current stack | ~8 B/param static (incl. EMA), 6 without | MEASURED accounting, `SCALING-LADDER.md:71-77` |
| Overhead residual | 1.62 GiB at 191M (peak 3.045 − static 1.426) | MEASURED, `SCALING-LADDER.md:75-77,39-41` |
| 191M peak | 3.045 GiB @ batch8192×seq2048, grad_checkpoint on, cuda_graph on | MEASURED, `SCALING-LADDER.md:39-41` |
| 600M est. | 6.09 GiB (8 B/param + 1.62) | ESTIMATE in ladder, `SCALING-LADDER.md:86` |
| 3B dense | 24.0 GiB (22.35 static + 1.62) | ESTIMATE, `CHEAP3B.md:145-147` |
| MOE3B monolithic | 23.05 GiB (2,876,467,413 × 8 B) | ESTIMATE from MEASURED total, `MOE3B.md:52,82-85` |
| FX | 1 USD = 3.0 BYN | ASSUMED, `CHEAP3B.md:70-72` (USD below = BYN/3.0, scales linearly with true rate) |
| Economy stack | int8 master 1 + int8 grads 1 + factored/GaLore ~0.05–0.3 B/param | **brief-given plan targets; `research/VRAM-LEAN.md` absent at read time** → entire economy/tier2 columns are ESTIMATE |

Discrepancies stated, not smoothed: (1) no RUNBOOK/MTS tier table exists in repo — tier ladder and 16/20 absence rest on the brief alone; (2) VRAM-LEAN.md absent → economy columns ESTIMATE; (3) "600M candidate (608M)" is brief-given — ladder arithmetic uses 600M exactly (`SCALING-LADDER.md:86`); both computed, tier verdicts identical.

## 1. Bytes/param breakdown by stack

| component | current ~8 B/p | economy ~3 B/p (ESTIMATE) | economy-tier2 ~1.5 B/p (ESTIMATE) |
|---|---:|---:|---:|
| weights / master | bf16 2.0 | int8 master 1.0 | int8 master 1.0 |
| grads | bf16 2.0 | int8 1.0 | compressed/factored ~0.5 combined (ESTIMATE — requires grads below int8-resident; unverified) |
| optimizer states | Adam-8bit m/v 2.0 | factored/GaLore 0.05–0.3 | included above |
| EMA shadow | bf16 2.0 (off ⇒ −2.0) | — | — |
| **named sum** | **8.0 MEASURED** | 2.05–2.3 named; **~0.7–0.95 of the 3.0 headline unallocated** (compute copy / EMA-int8 / fragmentation — brief gives headline only) | **1.5 headline only** (least-verified column) |
| **headline used** | 8.0 (6.0 no-EMA noted) | 3.0 | 1.5 |

## 2. Activation allowance and the 0.5 GiB context reserve (assumptions)

Ladder overhead 1.62 GiB (MEASURED only at 191M) = CUDA context + graph buffers + workspace + checkpointed layer inputs + recompute transient (`SCALING-LADDER.md:75-77`), at batch8192×seq2048, checkpointing on. To avoid double-counting, this doc splits it as **activation allowance 1.12 GiB + context/driver reserve 0.50 GiB = 1.62 GiB** (the split is an ASSUMPTION; only the total is measured). MINIMUM need = states + 1.12 + 0.50. Held constant across shapes per ladder assumption (`SCALING-LADDER.md:78-80`) — checkpointed inputs really grow ∝ layers×d_model, so large-shape totals are optimistic; ×2-overhead sensitivity in §6.

Batch sensitivity (ESTIMATE): checkpointed inputs scale ~linearly in tokens/step, context/workspace do not. Halving batch 8192→4096 saves ≤0.56 GiB at 191M geometry (half the 1.12 allowance); the fixed part of the allowance saves less. Doubling batch costs the mirror image.

Units: needs computed in GiB, converted to decimal GB (×1.0737) against MTS tiers labelled GB. If MTS "GB" actually means GiB, every tier verdict below gains one notch of headroom (4GB tier = 4.00 GiB not 3.73 GiB). Unverified — see §0.

## 3. Main table: minimum tier per shape × stack (EXTRAPOLATION beyond 8GB labelled)

BYN/day = tier_GB × 7.5 (linear; only the 4GB=30 and brief-given 8GB=60 points are owner-reported — 5/10/40/80 prices are linear extrapolation). USD/day @3.0 ASSUMED.

| shape (N) | stack | states GiB | +act 1.12 +ctx 0.50 | total GiB (GB) | min MTS tier | BYN/day | USD/day |
|---|---|---:|---:|---:|---|---:|---:|
| 191M (191,351,292) | current 8 | 1.43 | 1.62 | 3.05 (3.27) | **4GB** | 30.0 | $10.0 |
| 191M | economy 3 EST | 0.53 | 1.62 | 2.15 (2.31) | 4GB | 30.0 | $10.0 |
| 191M | tier2 1.5 EST | 0.27 | 1.62 | 1.89 (2.03) | 4GB | 30.0 | $10.0 |
| 600M cand. (608M) | current 8 | 4.53 | 1.62 | 6.15 (6.60) | **8GB** | 60.0 | $20.0 |
| 600M cand. | economy 3 EST | 1.70 | 1.62 | 3.32 (3.56) | 4GB | 30.0 | $10.0 |
| 600M cand. | tier2 1.5 EST | 0.85 | 1.62 | 2.47 (2.65) | 4GB | 30.0 | $10.0 |
| 3B dense (3.0B) | current 8 | 22.35 | 1.62 | 23.97 (25.74) | **40GB** | 300.0 | $100.0 |
| 3B dense | economy 3 EST | 8.38 | 1.62 | 10.00 (10.74) | 40GB | 300.0 | $100.0 |
| 3B dense | tier2 1.5 EST | 4.19 | 1.62 | 5.81 (6.24) | 8GB | 60.0 | $20.0 |
| 3B sparse MoE (2.876B total / 112M active) | current 8 | 21.43 | 1.62 | 23.05 (24.75) | **40GB** | 300.0 | $100.0 |
| 3B sparse MoE | economy 3 EST | 8.04 | 1.62 | 9.66 (10.37) | 40GB | 300.0 | $100.0 |
| 3B sparse MoE | tier2 1.5 EST | 4.02 | 1.62 | 5.64 (6.05) | 8GB | 60.0 | $20.0 |
| 35B monolithic (34.77B) | current 8 | 259.06 | 1.62 | 260.68 (279.90) | **no tier fits** | — | — |
| 35B monolithic | economy 3 EST | 97.15 | 1.62 | 98.77 (106.05) | no tier fits | — | — |
| 35B monolithic | tier2 1.5 EST | 48.57 | 1.62 | 50.19 (53.89) | 80GB (arithmetic only — joint 35B still rejected, `SPARSE-35B.md:13-15,151-156`) | 600.0 | $200.0 |

The 10→40GB cliff drives everything above 8GB: needs of 9.4–37.2 GiB all land on the 40GB tier because 16/20GB tiers are absent from the brief's MTS list (§0). Economy (~3 B/p) does **not** move any 3B shape off 40GB (10.37–10.74GB need vs 10GB tier); only tier2 (~1.5 B/p, ESTIMATE) does. If a real MTS 16GB package exists, 3B-economy drops to 16GB ≈ 120 BYN/day extrapolated — verify the rules PDF.

States are by **total** params (optimizer state exists for every expert, active or not) — sparsity changes FLOPs/token, not training VRAM, for monolithic joint training (`MOE3B.md:82-85`).

## 4. Staged shards (per-shard training only)

### MOE3B staged (core 45.3M + one expert column 17.69M; 160 columns, `CHEAP3B.md:220-229`; core split `MOE3B.md:58-59`)

Stage B shard = frozen core bf16 (45.3M×2) + trainable column (17.69M × stack) + top-4 partner experts bf16 resident (4×17.69M×2). Stage C = trainable core + all experts ternary resident (779MB, `MOE3B.md:107-108`).

| stage | current 8 | economy 3 EST | tier2 1.5 EST |
|---|---|---|---|
| B (1 column) | 1.97 GiB → **4GB**, 30 BYN/d | 1.89 GiB → 4GB | 1.86 GiB → 4GB |
| C (core + ternary experts) | 2.68 GiB → **4GB**, 30 BYN/d | 2.47 GiB → 4GB | 2.41 GiB → 4GB |

Overhead-bound: stack choice does not change the tier. 160 shard-passes run **sequentially on 1× 4GB VM** (160 days at 30 BYN/day = 4,800 BYN if run back-to-back — calendar cost, not a tier cost), or N columns in parallel on N independent 4GB VMs (§5b). Stage A skeleton (core + one routed-dense FFN, ~63M trainable) is smaller still → 4GB.

### 35B staged (core 1,135.6M frozen-resident + columns 934.3M; `SPARSE-35B.md:63-71,190-218`)

Stage B (binding): frozen core bf16 2.27GB + trainable column × stack + bf16 partner slot 1.87GB. Stage C: trainable core × stack + active experts ternary 0.51GB. Stage A skeleton (3.004B trainable) = 3B-dense rows in §3.

| stage | current | economy 3 EST | tier2 1.5 EST |
|---|---|---|---|
| B shard (36 shards sequential) | 8 B/p: 12.44 GiB → **40GB**, 300 BYN/d; no-EMA 6 B/p (doc's own config, `SPARSE-35B.md:196-201`): 10.70 GiB → 40GB | 8.09 GiB (8.68GB) → **10GB**, 75 BYN/d | 6.78 GiB (7.28GB) → **8GB**, 60 BYN/d |
| C (core trainable) | 10.55 GiB → **40GB**, 300 BYN/d | 5.26 GiB → **8GB**, 60 BYN/d | 3.68 GiB (3.95GB) → **4GB**, 30 BYN/d (0.05 GiB margin — treat as 5GB/37.5 BYN/d in practice) |

Note the local-vs-MTS difference: Stage B at 10.70 GiB fits the local 16GB card (`SPARSE-35B.md:200`) but on MTS decimal-GB tiers it needs 11.49GB → 40GB tier, because no 12/16GB package exists in the brief's list.

## 5. Slices: one run vs parallel experiments

**(a) ONE training run = 1 VM with the tier VRAM. Answer: 1 slice — always, at whatever package size.**

Pooling separate slice VMs does NOT sum into one training VRAM. ASSUMPTION (stated, repo-consistent): the MTS offering has no NVLink/RDMA between slice VMs — no repo file mentions any interconnect; pooling/interconnect/slice-TFLOP/s are all explicitly **unmeasured** (`CHEAP3B.md:117-119,191-195,289-305`; `TOP3B.md:216-224`; `AA-TOP1.md:174-183`). Without a fast interconnect, tensor/pipeline-parallel sharding of optimizer state across VMs is not credible at training step times; each VM's VRAM is a hard ceiling for any run placed on it. Precedent in-repo: two local GPUs without NVLink replicate state (DDP bench-only, no sharding — `MOE3B.md:87-89`, `TWO-GPU-DDP.md:10`), they do not pool. The earlier "≥6 slices by capacity if pooling exists" arithmetic (`TOP3B.md:221-224`) is conditional on pooling that has never been demonstrated — do not budget on it. A 1-day rent_bench (≤180 BYN, `CHEAP3B.md:289-295`) is the measurement that could overturn this.

**(b) Parallel experiments: N slices = N independent runs.** Cost linear in N (N × tier BYN/day), benefit = parallelism count only. Staged shards are the natural fit: 160 MOE3B columns or 36 35B-columns embarrassingly parallel across VMs at 1 VM each (stages A/C remain serial bottlenecks, `CHEAP3B.md:263-265`).

## 6. Special cases

**191M on 4GB — verdict: FITS on paper, thin margin, conditional.** Measured peak 3.045 GiB = 3.270GB vs 4GB tier (3.725 GiB decimal / 4.00 GiB if GiB-labelled): margin 0.68 GiB (18%) decimal, 0.96 GiB GiB-labelled. The measured peak already contains context/graph/workspace (the 1.62 residual), so the margin only has to absorb allocator fragmentation beyond the measured `peak_gib` (torch reserved-vs-allocated gap, driver-version differences on the slice) — plausibly 5–15% of footprint, i.e. inside the margin but not comfortably. Sensitivity: at ×2 overhead (3.24 GiB, the ladder's own stress case `SCALING-LADDER.md:221-222`) the need is 4.67 GiB = 5.01GB → **8GB tier**. Batch4096 fallback (ESTIMATE, §2): peak ≈3.05 − ≤0.56 ≈ **2.5 GiB**, restoring ~1.2 GiB margin at half the tokens/step (steps double for equal tokens — wall, not tier, cost).

**600M at ×2 overhead:** current-stack need 4.53+3.24 = 7.77 GiB = 8.34GB → flips 8GB→10GB tier. Economy stacks stay 4GB. Treat any tier verdict within 0.7GB of a boundary as provisional until overhead is measured at that shape/driver.

## 7. Minimum viable tier recommendation per shape

Smoke (200 steps) needs the same states as full pretrain — same tier — except 191M where batch4096 makes 4GB comfortable. Inference-only is a different, much smaller row (ternary resident weights + KV window; allowance 0.10 GiB ESTIMATE over the measured 16MiB window + KDA state, `SCALING-LADDER.md:101-111`; bf16-dequantised working set shown because our runtime may dequantise).

| shape | smoke 200 steps | full pretrain | inference-only (ternary / bf16-deq) |
|---|---|---|---|
| 191M | 4GB (batch4096 for margin) | 4GB conditional (§6), 8GB safe | 4GB / 4GB (0.38 GiB bf16 total MEASURED, `SCALING-LADDER.md:103`) |
| 600M (608M) | 8GB current; 4GB economy-EST | 8GB current; 4GB economy-EST | 4GB (0.16GB) / 4GB (1.13 GiB) |
| 3B dense | 40GB current/economy; 8GB tier2-EST | same | 4GB (0.92GB) / 8GB (5.59 GiB) |
| 3B sparse MoE monolithic | 40GB current/economy; 8GB tier2-EST | same | 4GB (0.89GB) / 8GB (5.36 GiB) |
| MOE3B staged shards | 4GB per shard VM, any stack | 4GB per shard VM | (monolithic row above) |
| 35B staged shards | Stage B: 40GB current-noEMA / 10GB economy / 8GB tier2 | same (Stage A = 3B rows; Stage C smaller, §4) | 10GB ternary-resident (9.52GB, bare fit) / 80GB bf16-deq (64.8 GiB); practical serving pages from NVMe (`SPARSE-35B.md:106-133`) |

## 8. Bottom line

- **Cheapest tier that trains 600M today (current stack, measured accounting): 8GB = 60 BYN/day ≈ $20/day.** 4GB (30 BYN/day) requires the ESTIMATE economy stack.
- **Cheapest tier that trains 3B-sparse: monolithic 40GB = 300 BYN/day** (current *and* economy — the missing 16GB tier is the whole story); **8GB under ESTIMATE tier2**; **staged per-shard 4GB = 30 BYN/day per shard VM** under any stack.
- **191M on 4GB fits** (0.68 GiB decimal margin) at batch8192, comfortably at batch4096; 8GB if overhead doubles on the slice driver.
- **One training run = one VM.** N slices buy N independent runs, never summed VRAM (no interconnect evidenced in repo or brief; rent_bench could overturn).

Reproduction: python3 arithmetic from §0–§2 inputs (GiB = 2^30; GB = 1e9; tiers 4/5/8/10/40/80; BYN/day = tier×7.5; USD = BYN/3.0). Spot identities: 191M current 1.426+1.62 = 3.045 GiB ✓ measured peak; 35B Stage B no-EMA 9.08+1.62 = 10.70 GiB ✓ `SPARSE-35B.md:200`. Repo writes: this file only.

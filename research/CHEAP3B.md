# CHEAP3B: cheapest credible path to a ≤3B-total, AA15-trajectory checkpoint

Date: 2026-12-12. Docs/arithmetic only. No code, no training, no rentals, no commit.
Labels: **MEASURED** (repo anchor), **VERIFIED-fetched** (primary pricing page fetched
this session, URL given), **REPORTED-BY-OWNER** (unverified owner claim),
**ASSUMPTION/ESTIMATE** (stated input, arithmetic shown).

Question: reach the first AA15-credible checkpoint of a ≤3B-total model without
market-rate dense training at the $46k tier (dense 3B × 600B tokens, Lambda central
$45,900, `research/TOP3B.md:207-211`), which the owner rejected.

**Definition used for ranking (DECISION):** first AA15-credible checkpoint = pass
gate **G1** of `research/TOP3B.md:294`: a 3B-total pretrain at Chinchilla tokens
(60B) with same-bytes BPB ≤0.68 on the BENCHMARKS 50KB slice (falsified if >0.70).
G1 is a trajectory gate, **not** AA Index >15: TOP3B G4 (`TOP3B.md:297`) and
`research/AA15.md:223-230` require Nanbeige-level Briefcase/AutomationBench plus
post-training, which no pretrain-only budget here buys. No index prediction is made
below beyond the gate language already in those docs. Cost to G1 is therefore cost
to 1.08e21 FLOPs banked (no efficiency multiplier banked; §8 shows the discounted
variants), plus post-training costs that are out of scope and uncosted in every path.

## 0. Verdict up front

| path | $ to G1 (1.08e21 FLOP) | wall to G1 | executable today? |
|---|---:|---:|---|
| E local staged sparse (electricity only) | **$180 / $541 / $1,082** @ tariff $0.05/$0.15/$0.30 per kWh | 430 d @29.10 TFLOP/s | Yes by VRAM design; quality risk §6E |
| D MTS (i) full-chip slice ≥50% duty | 2,500 BYN ≈ **$833** @3.0 BYN/USD ASSUMED | 13.9 d pooled ×6 slices | **Unverified** — rent_bench first (§7) |
| D MTS (ii) MIG-like 1/7 compute | 8,750 BYN ≈ **$2,917** | 48.6 d pooled ×6 | Unverified |
| C rented 1×H100 (dense or sparse isoFLOP) | **$3,790–4,890** Lambda; $2,890 RunPod PCIe Secure | 41.7 d (5.2 d on 8×) | Yes; effective TFLOP/s on our stack unmeasured |
| A local dense 3B / B local joint sparse | $541 arithmetic @ $0.15/kWh | 430 d arithmetic | **No — VRAM-blocked on 16GB card (§6A/B)** |

Cheapest banked $ to G1 is **E (local staged) at $541 mid-tariff**, but it is also the
slowest (430 d bare, before the ±30% staged band and any revisit passes). Cheapest
fast path is **D(i) MTS at ≈$833 / 13.9 d if verified**, else rented H100 at
$2.9–4.9k / 42 d. Nothing above $100 should be spent until the §7 measurements land.

## 1. Anchors (verified in repo this session)

| anchor | value | label / source |
|---|---|---|
| Dense 3B tiers: 60B $4.6k / 300B $23k / 600B $46k central; local 430 d @60B | C=1.08e21 / 5.40e21 / 1.08e22; 1,000/5,000/10,000 GPU-h @300 TFLOP/s | MEASURED doc + arithmetic, `TOP3B.md:155-176,207-211` |
| Local effective rate, 5070 Ti | **29.10 TFLOP/s median** (6·191M·25,343.9 tok/s, n=145,486); whole-run sustained 23,185 tok/s = 91.5% of median | MEASURED, `SCALING-LADDER.md:13-14` |
| Efficiency multipliers | evidence-only **×1.13** (vocab alone); plausible ×2.24 central (raw ×3.17^0.7 haircut), range ×1.06–4.45 | MEASURED/PENDING, `EFFICIENCY-BUDGET.md:10-15,125-155` (§8 here) |
| MoE3B shape | primary **2,876,467,413 total / 111,767,957 active body+router** (116,060,565 +embed-full, 4.03%); pilot NOT MEASURED, GPU0 held | MEASURED meta-build, `MOE3B.md:50-78,9-14` |
| Local electricity inputs | 0.35 kW wall × $0.15/kWh **ASSUMED, not metered** (`NUMBERS.md:174-177`); GPU draw observed 226 W (`INFERENCE-EFF.md:112-116`); BY tariff in that doc is 0.30 BYN/kWh ESTIMATE (`INFERENCE-EFF.md:109`) | ASSUMED, see §2 |
| MTS slices | 30 BYN/day per 4GB slice, linear | **REPORTED-BY-OWNER, unverified**, no repo artifact, `NUMBERS.md:181-183`, `TOP3B.md:216-224` |
| G1 gate | BPB ≤0.68 @60B pretrain pass; >0.70 falsified | DECISION gate, `TOP3B.md:294` |

## 2. Stated assumptions (never mix peak with effective)

- **FLOPs:** dense `C = 6·N·D`; MoE `C = 6·N_active·D` (router GEMM counted in
  `N_active`; GQA/KDA core term inside the measured local rate, ±15% at this shape,
  `MOE3B.md:94-105`). Frozen stages still pay near-full forward+backward FLOPs
  (`SPARSE-35B.md:163-165`).
- **Local effective:** 29.10 TFLOP/s median MEASURED. Sustained whole-run rate is
  91.5% of median; day counts below are median-rate bare unless stated (×1.093 for
  sustained, `SPARSE-35B.md:160-165`).
- **H100 effective:** **300 TFLOP/s per GPU ASSUMED** (range 250–350), i.e. ~30% MFU
  on ~989 TFLOP/s BF16 peak, never measured on our stack (`TOP3B.md:166-170,314-315`).
  Peak is never used as a rate anywhere below. 8×H100 assumes perfect scaling
  (optimistic; add 10–25%, `TOP3B.md:213-214`).
- **Local electricity:** wall draw **P = 0.35 kW ASSUMED** = brief's ~0.30 kW system
  draw × ~1.17 host overhead, consistent with the repo's only wall anchor
  (0.35 kW × $0.15/kWh ASSUMED, `NUMBERS.md:174-177`) over the observed 226 W GPU
  draw (`INFERENCE-EFF.md:114`). Not metered. BY household tariff is **unknown** in
  repo (0.30 BYN/kWh ESTIMATE at `INFERENCE-EFF.md:109` is an estimate, not a bill),
  so all local $ are given at three tariffs. Energy: `kWh = hours × 0.35`;
  G1 needs 10,309 h ⇒ **3,608 kWh** ⇒ **$180 @0.05 / $541 @0.15 / $1,082 @0.30**
  (at a flat 0.30 kW instead of 0.35 kW: 3,093 kWh ⇒ $155/$464/$928, −14%).
- **FX for MTS:** **1 USD = 3.0 BYN ASSUMED** for arithmetic only (no fetched NBRB
  rate this session; replace at purchase). BYN figures are the primary ones; USD
  scales linearly with the true rate.
- **Vocab/multiplier:** no multiplier is banked in §§6–7. Evidence-only ×1.13 and
  plausible ×2.24 (`EFFICIENCY-BUDGET.md:130-154`) are shown only as sensitivity
  in §8. The 64k-vocab ×1.127 is the sole MEASURED quality lever (`:72,130-131`).

## 3. Token targets and what "60B sparse" is not

Sparse active used below: **116.06M** (+embed-full convention, `MOE3B.md:73-74`;
body-only 111.77M changes every sparse figure by <4% and is shown in §6B).

```
dense 3B × 60B tokens:   C = 6·3.0e9·60e9            = 1.08e21   (G1 compute)
sparse × 60B tokens:     C = 6·116.06e6·60e9         = 4.18e19   = 2.32B dense-equiv tokens
sparse × 300B tokens:    C = 6·116.06e6·300e9        = 2.09e20   = 11.6B dense-equiv tokens
sparse isoFLOP to G1:    D = 1.08e21/(6·116.06e6)    = 1,551B tokens
```

A 60B-token sparse run is **25.9× less compute than G1**, however many raw tokens it
shows. $/1M *raw* tokens therefore flatters sparse by the total/active ratio (~25×)
and must not be compared across active sizes; $/dense-equiv-token is FLOP-invariant
on fixed hardware. Sparse only beats dense per-FLOP if the pending isoFLOP pilot
passes (`MOE3B.md:186-187`: MoE BPB ≤ dense+0.01 at equal FLOPs, router grad >0) —
today every in-repo live-router MoE measurement is negative (`MOE3B.md:18-24,215-225`).

Token throughput at stated effective rates (tok/s = rate/(6·N_active)):

| | local 29.10 TF | 1×H100 @300 TF ASSUMED |
|---|---|---|
| dense 3B (active 3.0B) | 1,617 tok/s = 0.140B/day | 16,667 tok/s = 1.44B/day |
| MoE3B sparse (active 116.06M) | 41,789 tok/s = 3.61B/day | 430,800 tok/s = 37.2B/day |

(MOE3B's own table at 250 TF H100-class: ~359,000 tok/s sparse, `MOE3B.md:99-102`;
the 300 TF column here is TOP3B's assumption, kept consistent across paths.)

## 4. Rental prices (fetched this session)

- **Lambda — VERIFIED-fetched** https://lambda.ai/pricing (this session): H100 PCIe
  1× **$3.79/GPU-h**, H100 SXM 1× **$4.69**, 1× SXM (24 vCPU tier) **$4.89**, HGX
  H100 8× **$4.59/GPU-h**; 1-Click H100 clusters $5.54–6.16. Same figures as
  `TOP3B.md:199-205`; range used below **$3.79–4.89, central $4.59**.
- **RunPod — VERIFIED-fetched** https://www.runpod.io/pricing (page dated
  2026-12-11, fetched this session): H100 PCIe Community **$1.99/h** / Secure
  **$2.89/h**; H100 SXM Community **$2.69/h** / Secure **$4.39/h**; H100 NVL
  Community $2.59 / Secure $3.19. Community = marketplace hosts (reliability/
  preemption risk is the buyer's to test); Secure is the credible full-chip floor.
- **MTS — REPORTED-BY-OWNER, unverified:** 30 BYN/day per 4GB slice
  (`NUMBERS.md:181-183`). No fetched MTS price page; slice GPU model, duty, and
  pooling all unknown (`TOP3B.md:216-224,316-317`).

## 5. Quality tiers (tied to TOP3B gates; no invented index numbers)

- **Pre-G1** (<1.08e21 FLOP pretrain): cannot pass or fail G1; trajectory unproven.
  All 60B-sparse-token runs are here (2.32B dense-equiv) unless a future pilot
  proves a per-FLOP sparse win large enough to close a 25.9× compute gap — no
  in-repo evidence supports that (`EFFICIENCY-BUDGET.md:144` banks MoE at only
  ×1.55 ASSUMED inside the plausible product, gate F1 pending).
- **G1-credible** (1.08e21 FLOP, BPB measured ≤0.68): first checkpoint that may
  proceed to G2 anneal/SFT and G3/G4 (`TOP3B.md:294-297`). Passing G1 still says
  nothing about Index >15 (`AA15.md:223-230`).
- **300B/600B dense tiers** (TOP3B §4a) are the rejected-cost region: $23k/$46k
  rented central. They buy overtraining headroom beyond G1, not G1 itself.

## 6. Paths A–E

### A. Local dense 3B Chinchilla (60B) — arithmetic only, VRAM-blocked

- C: 60B → 1.08e21; 300B → 5.40e21; 600B → 1.08e22 (`TOP3B.md:155-159`).
- Single-run time on one 5070 Ti @29.10 TF: **430 d / 2,148 d / 4,296 d**
  (`TOP3B.md:172-176`). GPU0+GPU1 "parallel experiments" style is **not** a
  single-run speedup: two-GPU DDP is bench-only and replicates states, no sharding
  (`MOE3B.md:87-89`). Tokens reachable: **4.19B in 30 d, 12.6B in 90 d**.
- Electricity @0.35 kW wall: 60B = 3,608 kWh ⇒ **$180/$541/$1,082** @
  $0.05/$0.15/$0.30 per kWh; $/1M tokens $0.0030/$0.0090/$0.0180.
- **Blocker:** dense 3B static state 3.0B×8 B = 22.4 GiB + 1.62 GiB overhead ≈
  **24.0 GiB vs 14.9 GiB usable** (SCALING-LADDER §3 accounting via
  `MOE3B.md:82-85`). The 430 d figure assumes a card this machine does not have.
  Quality if it ran: 60B = the G1 test itself; 30/90 d tokens are pre-G1.

### B. Local sparse 3B-total / 116M-active — arithmetic only, VRAM-blocked joint

- C: **60B → 4.18e19** (16.6 d local @41,789 tok/s); **300B → 2.09e20** (83.1 d).
  (Body-only 111.77M: 4.02e19 / 2.01e20; 16.0 d / 80.0 d — immaterial.)
- Tokens reachable (1 card, arithmetic): **108B in 30 d; 325B in 90 d**.
- Electricity @0.35 kW: 60B = 140 kWh ⇒ **$7/$21/$42**; 300B = 698 kWh ⇒
  **$35/$105/$209** (@0.05/0.15/0.30). $/1M raw tokens $0.00035 @ $0.15/kWh —
  meaningless across active sizes (§3); per dense-equiv token it equals path A.
- **Blocker:** monolithic primary states 2,876,467,413×8 B = 21.43 GiB + 1.62 GiB
  overhead = **23.05 GiB vs 14.9 usable (+8.15 GiB)**; EMA-off 6 B/param still
  +2.79 GiB over (`MOE3B.md:82-92`). Joint local training is impossible today;
  §6E is the local form that fits. Eager-dispatch overhead at this shape is
  unmeasured and not in these tok/s (`MOE3B.md:104-105`).
- Quality: 60B and 300B sparse tokens are **pre-G1** (2.32B / 11.6B dense-equiv).

### C. Rented full H100 (market) — same targets, fetched range

GPU-hours @300 TF ASSUMED = C/(300e12·3600); cost invariant to 1-vs-8 packaging
before scaling loss (wall ÷8 on 8×, `TOP3B.md:172-176,213-214`).

| target | GPU-h | wall 1× | Lambda $3.79–4.89 (central 4.59) | RunPod PCIe Secure $2.89 | $/1M raw tok (Lambda central) |
|---|---:|---:|---:|---:|---:|
| dense 60B (= G1) | 1,000 | 41.7 d | $3,790–4,890 (**$4,590**) | $2,890 | $0.0765 |
| dense 300B | 5,000 | 208 d | $18,950–24,450 ($22,950) | $14,450 | $0.0765 |
| dense 600B | 10,000 | 417 d | $37,900–48,900 ($45,900) | $28,900 | $0.0765 |
| sparse 60B tok | 38.7 | 1.61 d | $147–189 ($178) | $112 | $0.0030 raw |
| sparse 300B tok | 193 | 8.06 d | $733–946 ($888) | $559 | $0.0030 raw |
| sparse isoFLOP G1 (1,551B tok) | 1,000 | 41.7 d | $3,790–4,890 ($4,590) | $2,890 | $0.0030 raw / $0.0765 dense-equiv |

- Tokens reachable, single H100: dense **43B in 30 d / 130B in 90 d** (G1 crossed
  ~day 42); sparse **1,117B in 30 d / 3,350B in 90 d** (G1-iso crossed ~day 42 at
  the same FLOPs). One GPU-month costs 720 h × rate regardless of model =
  $3,305 Lambda central / $2,081 RunPod PCIe Secure.
- Quality: dense 60B rented is the only path that reaches the G1 test with a
  measured-on-paper $ and a card that fits (80GB ≫ 23.05 GiB states,
  `MOE3B.md:91-92`). Sparse-rented reaches G1 compute only at 1,551B tokens and
  only matters if the pilot (§7) proves sparse ≥ dense per FLOP.

### D. MTS Cloud slices — REPORTED-BY-OWNER, two scenarios, both unverified

Price: 30 BYN/day per 4GB slice, linear (`NUMBERS.md:181-183`). Memory floor for
a joint 3B-total run ≈24 GB states ⇒ **≥6 slices by capacity if pooling exists at
all** (`TOP3B.md:221-224`). Linear per-slice pricing makes total BYN
pooling-invariant under perfect scaling: BYN = 30 × slice-days, and slice-days =
C/(eff_TFLOP/s × 86,400). Pooling/interconnect reality is unmeasured — that is
the whole risk (§7).

- **Scenario (i) full-chip time-slice, ≥50% duty:** eff = 300×0.50 =
  **150 TFLOP/s per slice ASSUMED** (TOP3B's full-chip effective rate × stated duty).
- **Scenario (ii) MIG-like 1/7 compute:** eff = 300/7 = **42.9 TFLOP/s per slice**
  (brief's scenario; a 4GB slice is ~1/20 of an 80GB card's memory, so 1/7 compute
  is if anything generous — flagged, not resolved).

| target | (i) 150 TF/slice | (ii) 42.9 TF/slice |
|---|---|---|
| sparse 60B tok (4.18e19) | 3.22 slice-days = **97 BYN ≈ $32**; pooled×6 wall 0.54 d | 11.28 slice-days = **339 BYN ≈ $113**; pooled×6 1.88 d |
| sparse isoFLOP G1 (1.08e21) | 83.3 slice-days = **2,500 BYN ≈ $833**; pooled×6 13.9 d | 291.7 slice-days = **8,750 BYN ≈ $2,917**; pooled×6 48.6 d |

- Tokens reachable (sparse, pooled ×6): (i) 111.7B/day ⇒ **3,350B in 30 d**;
  (ii) 31.9B/day ⇒ **957B in 30 d / 2,871B in 90 d**. Slice cost is fixed by
  slices×days: ×6 slices ⇒ **900 BYN/30 d, 2,700 BYN/90 d** (≈$300/$900 @3.0
  ASSUMED) in either scenario — scenarios change tokens/day, not the day rate.
- $/1M raw sparse tokens: (i) $0.00054, (ii) $0.00188 (USD @3.0 ASSUMED).
- Quality: identical FLOP accounting to C. MTS buys wall-clock/$ only
  (`EFFICIENCY-BUDGET.md:78,103-111`); it changes no quality per FLOP. **No $/day
  comparison to H100 dollars is credible until slice TFLOP/s + pooling are
  measured** (`AA-TOP1.md:174-183` says the same).

### E. Staged expert training, local (SPARSE-35B logic scaled to MOE3B) — the feasible local path

Scaled protocol (DECISION, from `SPARSE-35B.md:158-245`): **Stage A** core-first
dense skeleton (core = attn 21,451,101 + shared FFN 17,694,762 + embed 4,292,608 +
router 1,843,214 ≈ 45.3M, `MOE3B.md:58-59`, plus one routed-dense FFN) → **Stage B**
one expert column at a time (160 columns × 17.69M params each; core frozen, tokens
pre-clustered before any router exists) → **Stage C** router+core joint fine-tune,
experts frozen, router distilled to Stage-B cluster assignments → **Stage D** SFT.
Stage VRAM fits by construction (the 35B version's worst stage was 10.70 GiB of
14.9, `SPARSE-35B.md:196-202`); the 3B version's core+one-column shard is far
smaller. Frozen stages still execute the full active path, so tok/s ≈ 41,789
local throughout, ±30% ESTIMATE (`SPARSE-35B.md:163-165`).

Passes ≠ unique tokens: the 35B reference spends 42.2B passes for 20B unique
(A20+B20+C2+D0.2, `SPARSE-35B.md:235-245`, ratio ×2.11). Scaled budgets:

| staged budget | passes | wall local | electricity @0.35 kW ($0.05/$0.15/$0.30) |
|---|---:|---:|---:|
| E-60: ~60B unique target (A/B/C/D ≈ 60/60/6/0.6B passes) | ~127B | **35.1 d** | 295 kWh ⇒ **$15/$44/$89** |
| sparse 300B passes (no uniqueness claim) | 300B | 83.1 d | 698 kWh ⇒ $35/$105/$209 |
| E-G1: isoFLOP to dense-60B | 1,551B | **430 d** (×1.093 sustained ≈470 d) | 3,608 kWh ⇒ **$180/$541/$1,082** |

- Tokens reachable (passes, 1 card): **108B in 30 d; 325B in 90 d** — at the ×2.11
  reference ratio ≈51B unique in 30 d. Per expert column in E-60 Stage B:
  60B/160 = **375M passes/column**.
- Quality risks, ranked (all from `SPARSE-35B.md:309-340` + `MOE3B.md:215-225`):
  1. **Router distilled second (top risk).** Experts upcycled as identical copies
     give the router no signal; routing among identical functions is invisible to
     the loss. Mitigation is ordering: cluster-assigned shard training first
     breaks symmetry with data, router distillation second in Stage C, gated on
     router grad >0 and non-degenerate chosen-expert distribution
     (`SPARSE-35B.md:311-323`). Our measured history is two router failures
     (inert k=1 grad 0; 16-exp top-2 −0.0011 BPB at ×1.5–2 step time,
     `MOE3B.md:18-24`).
  2. **Sequential forgetting:** each column trains, freezes, then Stage C/D move
     the core under it (`SPARSE-35B.md:324-328`). Revisit passes cost wall linearly.
  3. **Per-expert ternary tax unmeasured** at shard token counts (35B doc: experts
     see 0.4–0.6 tok/param vs the ≥100B-token parity regime,
     `SPARSE-35B.md:302-307`); E-60 columns see 375M passes each — better than
     35B's 556M-per-934M-column ratio in tok/param-of-column? No: 375M/17.69M
     ≈21 passes/param per column-param vs Chinchilla-on-active 20 — stated so the
     comparison is honest, but per-expert-layer tok/param differs from dense;
     measure quantisation delta at the Stage-B gate, do not assume.
  4. **E-G1 is pre-G1 until 430 d:** E-60 compute is 8.8e19 FLOP ≈ 4.9B
     dense-equiv tokens. Staging buys VRAM feasibility, **zero FLOP savings**.
     Both GPUs can run independent shards in parallel (parallel-experiments style,
     not DDP): wall halves only if columns are independent — Stage A/C remain
     serial bottlenecks; not banked in the table above.

## 7. Recommendation, ranked by $ to first G1-credible checkpoint

Banked ranking (1.08e21 FLOP, no multiplier, §5 definition):

1. **E — local staged sparse: $180/$541/$1,082 by tariff, 430–470 d.** Cheapest
   banked $, executable today, slowest. $/1M dense-equiv tokens $0.0090 @ $0.15/kWh.
2. **D(i) — MTS full-chip slices: 2,500 BYN ≈ $833, 13.9 d pooled×6 — IF verified.**
   Second cheapest and fastest, but the eff-TFLOP/s input is an assumption stacked
   on an owner-reported price. Not credible until §7's rent_bench passes.
3. **D(ii) — MTS MIG 1/7: 8,750 BYN ≈ $2,917, 48.6 d pooled×6.** Still under rented
   Lambda central; same verification gate.
4. **C — rented H100 isoFLOP: $3,790–4,890 Lambda ($2,890 RunPod PCIe Secure),
   41.7 d on 1×.** The only fully-priced, fit-in-VRAM, immediately executable path
   to dense G1 — and the fallback if D fails verification or sparse fails pilot
   (dense-rented needs no pilot).
5. **A/B local joint: excluded** — arithmetic $541 but VRAM-blocked (§6A/B).

**Single cheapest path: E at $541 mid-tariff electricity to G1 compute** — with
the explicit caveat that its calendar cost is ~14 months and its quality rests on
the router-distilled-second risk (§6E). If wall-clock matters, the cheapest
*credible-if-verified* path is D(i) at ≈$833 / 13.9 d.

**Top risk + mitigation (costed):** MTS slice compute/pooling/duty are unverified
(`TOP3B.md:216-224`). Mitigation = **1-day rent_bench: 6 slices × 1 day = 180 BYN
≈ $60 @3.0 ASSUMED** measures pooled sustained TFLOP/s, duty over hours, usable
pooled VRAM vs the 24GB floor, and interconnect scaling in one shot (a single-slice
30 BYN ≈ $10 probe suffices for per-slice TFLOP/s alone). Pair with a 1 GPU-h
RunPod PCIe Secure probe (**$2.89**) to measure our-stack H100 effective TFLOP/s
before ever committing 1,000 GPU-h against the ASSUMED 300.

**Must be measured before spending >$100 (all of, in order):**

1. **MOE3B isoFLOP pilot** (`MOE3B.md:161-187`, queued commands there): dense 800
   steps vs MoE 12,432 steps at equal FLOPs, ideal ~13.2 min/arm @29.10 TF ESTIMATE
   once GPU0 frees. Gate: MoE BPB ≤ dense+0.01, router grad >0 every layer, dead
   experts <20%, eager overhead measured. Decides sparse (B/D/E) vs dense (C).
   Cost: local electricity ≈ $0.01. **Do not spend on sparse at scale before this.**
2. **MTS 1-day rent_bench** above (≤180 BYN ≈ $60): sustained TFLOP/s/slice,
   duty, pooling ×6 scaling, pooled VRAM, interconnect, written price/terms.
   Pass bar stated in advance: (i) needs ≥150 TFLOP/s/slice sustained to price
   as in §6D; between 43–150 TFLOP/s reprice by the measured rate; <43 TFLOP/s
   kills MTS vs rented.
3. **Metered wall power + sustained tok/s at target shape:** replace ASSUMED
   0.35 kW (`NUMBERS.md:174-177`) with a meter reading; apply the 91.5% sustained
   factor (`SCALING-LADDER.md:14`) — local $ move ±15% on this alone.
4. **Staged-shard VRAM peak** at MOE3B shape (core + one column trainable) vs
   14.9 GiB, and per-stage tok/s (frozen-stage ±30% band, `SPARSE-35B.md:163-165`).
5. **H100 effective TFLOP/s on our stack** (1 GPU-h probe) if C becomes the path;
   TOP3B's 300 TFLOP/s has never been measured on our code (`TOP3B.md:314-315`).
6. **Data uniqueness budget** for staged passes (passes ≠ unique,
   `SPARSE-35B.md:244-245`) and the 64k-vocab fertility gate re-confirmed on the
   final mix before token counts are promised (`EFFICIENCY-BUDGET.md:72`).

Until 1–2 land, the only spend this study endorses is the probes themselves
(≈$60 MTS + $2.89 H100 + ~$0.01 local pilot electricity — all under the $100 line).

## 8. Sensitivity: banked multipliers (not in the ranking)

`EFFICIENCY-BUDGET.md:125-155`: evidence-only ×1.13 (vocab, MEASURED); plausible
×2.24 central = (1.052·1.30·1.55·1.15·1.30)^0.7, range ×1.06–4.45, vs *our naive
dense baseline* — most of that stack is already inside frontier recipes, so the
incremental edge over frontier is ~×1.1–1.5 (`:157-165`). Applied mechanically to
G1's 1.08e21 FLOP (ASSUMPTION, quality gate open):

| divisor | FLOP needed | local days | GPU-h @300 TF | Lambda central | local elec @ $0.15/kWh |
|---|---:|---:|---:|---:|---:|
| ×1.13 evidence-only | 9.56e20 | 380 d | 885 | $4,062 | $479 |
| ×2.24 plausible central | 4.82e20 | 192 d | 446 | $2,049 | $242 |

These do not change the ranking order (every path scales by the same divisor);
they change affordability. Bank ×1.0 until pilot + vocab gates measure more.

## Appendix: reproduction (CPU arithmetic only, this session)

All day/$/token figures recomputed with python3 from the stated inputs:
local 29.10e12 FLOP/s; H100 300e12 FLOP/s ASSUMED; active sparse 116.06e6;
wall 0.35 kW; FX 3.0 BYN/USD ASSUMED; MTS eff 150e12 / (300e12/7).
Spot identities: dense60 local h = 1.08e21/29.10e12/3600 = 10,309 h = 429.6 d ✓
(TOP3B 430 d); sparse60 H100 GPU-h = 4.178e19/300e12/3600 = 38.7 h ✓.
Repo writes: this file only. No code, no training, no rentals, no commit.

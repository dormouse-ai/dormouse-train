# Artificial Analysis top-1 target spec

Date: 2026-12-12. Docs only. No code, no commit.

Labels: **VERIFIED** = primary page fetched this session (URL given);
**REPORTED** = secondary source. Ours: **MEASURED** (repo file:line) vs
**PROJECTED/ESTIMATE** (arithmetic shown, never mixed in one cell).

Primary URLs fetched this session:
- Leaderboard: https://artificialanalysis.ai/leaderboards/models
- Methodology: https://artificialanalysis.ai/methodology
- Intelligence benchmarking: https://artificialanalysis.ai/methodology/intelligence-benchmarking
- Model pages: /models/claude-fable-5-2, /models/gpt-6-3-astra,
  /models/gemini-4-neon, /models/gemini-4-carbon, /models/claude-opus-5-5,
  /models/kimi-k3-1-pro (all under https://artificialanalysis.ai)
- DeepSeek-V3: https://arxiv.org/abs/2412.19437
- H100 rental: https://www.runpod.io/pricing (updated 2026-12-11 per page)

AA site was reachable. No secondary-source fallback was needed for AA
numbers. Web search returned no results on two H100 queries; rental
prices below are VERIFIED from the RunPod pricing page directly.
Lambda pricing page fetch timed out (exact failure: request timeout);
not used.

## 1. AA reality table

### 1.1 Top 5 distinct model families by Intelligence Index v5.0.2

Rows on the leaderboard are effort variants of the same weights.
Distinct-family top 5 (**VERIFIED**, leaderboard + model pages fetched):

| # | Model (best effort row) | Index | Params | Context | $/1M in / out | Output tok/s | $/task | min/task | Released |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Claude Fable 5.2 Max (Anthropic) | 65 | undisclosed (`-`) | 1M | $8.00 / $40.00 | 108 | $26.54 | 42.1 | 2026-11-09 |
| 2 | GPT-6.3 Astra Max (OpenAI) | 64 | undisclosed (`-`) | 1M | $8.00 / $40.00 | 60 | $6.13 | 12.5 | 2026-12-11 |
| 3 | Gemini 4 Neon Xhigh (Google) | 62 | undisclosed (`-`) | 1M | $3.00 / $15.00 | 114 | $6.44 | 20.7 | 2026-11-18 |
| 4 | Gemini 4 Carbon High (Google) | 60 | undisclosed (`-`) | 1M | $4.00 / $20.00 | 80 | $7.76 | 25.6 | 2026-10-28 |
| 5 | Claude Opus 5.5 Max (Anthropic) | 59 | undisclosed (`-`) | 1M | $4.00 / $20.00 | 117 | $10.04 | 24.8 | 2026-09-22 |

Effort-variant rows between them (**VERIFIED**, leaderboard): Astra
Persistent 63 (rank 3 overall), Fable 5.2 Xhigh 62, Astra Xhigh 62.
Params are `-` (not disclosed) for every top-5 family on AA; do not
invent counts. All five are reasoning models, text(+image, Astra/Neon/
Carbon also speech+video) input, text output.

Open-weights scale reference (**VERIFIED**, Kimi model page): Kimi
K3.1 Pro Index 47, **2.8T total / 104B active**, 1M context, $2.00/$10.00,
30 tok/s, released 2026-10-23 — the highest-ranked open-weights model.
For calibration inside the same leaderboard: DeepSeek V4.1 Flash 1017
Max Index 32, $0.60/task (leaderboard row, VERIFIED). The gap between
open-weights #1 (47) and proprietary #1 (65) is 18 points.

### 1.2 Intelligence Index formula (as published)

**VERIFIED** (methodology/intelligence-benchmarking, fetched): Index
v5.0.2 is a weighted average across four categories at 25% each —
Knowledge Work, Coding, Science, General — over 9 evaluations:

| Category (25% each) | Evaluation | Weight |
|---|---|---:|
| Knowledge Work | AA-Briefcase v1.1 (agentic, Elo-normalized `clamp((Elo-500)/2000)`) | 15% |
| Knowledge Work | AutomationBench-AA (657 SaaS tasks, REST tools) | 5% |
| Knowledge Work | GDP.pdf (100 long-PDF tasks, rubric all-pass) | 5% |
| Coding | FrontierCode-AA 2.0 (132 repo tasks, tests+rubric) | 15% |
| Coding | Terminal-Bench 4.1 (66 tasks, pass@1 x3) | 10% |
| Science | Terminal-Bench-Science 0.1 (70 tasks, pass@1 x3) | 15% |
| Science | CritPt v2 Hard Subset (40 physics problems, pass@1) | 10% |
| General | AA-Omniscience v1.1 Accuracy (3,000 questions) | 10% |
| General | AA-Omniscience v1.1 Non-Hallucination (1 - hallucination rate) | 5% |
| General | HLE-Diamond (1,000 questions, pass@1) | 10% |

Protocol (**VERIFIED**, same source): primarily text, English, zero-shot
instruction-prompted; temperature 0 (non-reasoning) / 0.6 (reasoning);
pass@1 aggregated over repeats; E2B sandboxes for agentic evals;
cost/time per task use each benchmark's Index weight and provider
token counts. 50 of the 100 points sit in agentic tool-use evals
(Briefcase+AutomationBench+FrontierCode+TB 4.1+TB-Science = 60 points
with tools; GDP.pdf, Omniscience, HLE are tool-free). Price/speed are
**not** in the Index: they are separate leaderboard columns (cost/task,
time/task, output tok/s, TTFT). Blended price uses a 7:2:1
cache-hit/input/output ratio (**VERIFIED**, methodology page).

Consequence for us: AA score = mostly agentic execution + frontier
knowledge/reasoning breadth, under zero-shot chat prompting. A base
model with no instruction/chat format scores ~0 regardless of BPB.

## 2. Our current position (measured only)

No AA evaluation has ever been run on any of our checkpoints. Our
Intelligence Index score today is **NOT MEASURED** — not zero, unknown.
What exists, labelled precisely:

| AA component | Ours MEASURED | Gap |
|---|---|---|
| Knowledge Work (25%) | Nothing comparable run. Same-bytes BPB 1.115 on 50KB heldout (400M dense2) vs SmolLM2-135M 0.678 same bytes (`research/NUMBERS.md:44-48`, `research/BENCHMARKS.md:12-13,30`) | NOT MEASURED on any Index eval |
| Coding / TB 4.1 (10% of Index) | Official TB 4.1 harness 0/21 (21 of 66 run) (`research/TB41-RESULT.md:7-15` via `research/NUMBERS.md:129-131`); synthetic fix3 3/3 pass@1, N=3, temp 0, csv/json/sort (`runs/sft_posttrain_fix3/fix3_at1.json`, `research/NUMBERS.md:132-135`) | 0% real vs Astra 67.3% VERIFIED (Astra announcement table, `research/NUMBERS.md:126-128`); N=3 synthetic not comparable |
| Science (25%) | Two/three-digit addition 0/100 exact (`research/BENCHMARKS.md:15-16`); ARC-Easy 24.0% ≈ chance 25.04%, n=200 (`research/NUMBERS.md:54-55`) | NOT MEASURED on CritPt/TB-Science |
| General (25%) | BPB 0.9432 gate_base @1.9B tokens, clean pre-SFT point (`research/SCALING-LADDER.md:29-31`); tail-median 0.9527 @1.2B (`:18`). The 0.9236 figure is post-SFT, do not quote as base quality | MMLU/GPQA/Omniscience/HLE: NOT MEASURED |
| Long context (not in Index; GDP.pdf needs long-doc reading) | Needle 0/20 @256k, 0/40 @32k cross-seam, corrected harness (`research/NIAH-FIX-RESULTS.md:33-36`); design claims 4M stream scoped (`research/NEXT-MODEL-ARCH-v3.md:229-235`) | Window on paper 4x theirs; retrieval measured 0 |
| Speed (separate column) | Decode batch1 **241.8 tok/s** CUDA-graph, dense2 400M ckpt, prior graph record (`research/BENCHMARKS.md:17,55`); batch16 1,701 tok/s aggregate. CPU fp32 decode **14.65 tok/s** on fix3 ckpt (`research/INFERENCE-EFF.md:120-122`) — brief's "14.7" is this number rounded. Prefill NOT MEASURED | Theirs 60-117 tok/s output at frontier quality; ours 241.8 at far lower quality. Not a win |
| Cost (separate column) | Local electricity arithmetic $0.060/1M decode b1 (ASSUMED 0.35kW × $0.15/kWh, not metered) (`research/NUMBERS.md:174-180`) | ~660x under Astra output price per token, at incomparable quality |
| Training rate | 29.10 TFLOP/s median, 25,343.9 tok/s, steps>1000, 191M (`research/SCALING-LADDER.md:13-14`) | — |

Plain statement: on every Index component we are either at chance or
unmeasured. Any AA-style submission today would rank at or near the
bottom of the 140-model leaderboard, below Gemma-4-E4B-class models
(Index 5, VERIFIED leaderboard row). That is an inference from
chance-level synthetic scores, labelled ESTIMATE, not a measurement.

## 3. Scale arithmetic to top-1 territory

### 3.1 Anchor correction (load-bearing)

The brief states "DeepSeek V3 published 2.664e24 FLOPs — verify".
**Verification result: NOT VERIFIED as published.** The V3 paper
abstract (fetched, https://arxiv.org/abs/2412.19437) states 671B total,
37B active/token, 14.8T tokens, **2.788M H800 GPU-hours full training**
(2.664M pretraining per breakdown, `research/NUMBERS.md:207-211`).
The paper does not state total FLOPs. The figure 2.664e24 appears to
conflate "2.664M GPU-hours" with FLOPs; it implies exactly 30.0B active
params under 6ND (arithmetic this session), which is not the paper's
37B. Correct derived anchor: C = 6 × 37e9 × 14.8e12 = **3.29e24 FLOP**
(arithmetic, MoE active-param convention). All timelines below use
3.29e24 and show the brief's number only where it changes nothing
conclusion-wise (it does not: same order, same verdict).

Cross-check: 3.29e24 over 2.788M H800-hours = 328 TFLOP/s/GPU implied
effective; against H800 BF16 peak 989 TFLOP/s that is 33% MFU —
consistent with large-run norms, not invented.

DeepSeek-V3 scale is a **floor** for top-1 territory, not the target:
V3-era capability sits far below today's Index-65 frontier (compare
DeepSeek V4.1 Flash at Index 32 on today's board), and top-5 params are
undisclosed. Top-1 needs DS-V3-scale pretrain **times a multiple**,
plus frontier-scale SFT/RL. The multiple is undisclosed by every
lab; §5 states it as a range, not a point.

### 3.2 (a) Local measured rate

Rate: 29.10 TFLOP/s median on one RTX 5070 Ti (`research/SCALING-LADDER.md:13-14`).
Time = C / 29.10e12 seconds (arithmetic this session):

| Run | C (FLOP) | Local wall |
|---|---:|---|
| Current 191M @1.9B tok | 2.18e18 | 0.9 days (measured run history consistent) |
| C600: 600M @12B Chinchilla | 4.32e19 | 17.2 days bare (`research/SCALING-LADDER.md:54`) |
| SPARSE-35B staged ref (42.2B passes @3B active) | 7.61e20 | 303 days ≈ 10-11 mo (`research/SPARSE-35B.md:16,235-237`) |
| ARCH-BEST 33B headline (3.44e21) | 3.44e21 | 3.7 years single-card |
| DS-V3-equivalent pretrain | 3.29e24 | **3,583 years** — not a plan |

### 3.3 (b) Rented H100 (VERIFIED prices, stated MFU)

H100 SXM BF16 peak 989 TFLOP/s (spec-sheet constant, ESTIMATE input).
Effective = peak × MFU. MFU 40% central (DS-implied 33% as low case,
50% as high case). Prices **VERIFIED** fetched from
https://www.runpod.io/pricing (2026-12-11):
H100 SXM Community $2.69/hr, Secure Cloud $4.39/hr, Clusters
$5.27/GPU/hr (clusters capped at 64 GPUs on that page; 1024-GPU needs
reserved/enterprise contract — price on request, so $5.27 is a
listed-cluster anchor, not a 1024 quote).

| Target C | GPU-hours @40% MFU | Cost @$2.69 | Cost @$4.39 | Cost @$5.27 |
|---|---:|---:|---:|---:|
| ARCH-33B pretrain 3.44e21 | 2,420 | $6.5k | $10.6k | $12.8k |
| DS-V3 pretrain 3.29e24 | 2.31M | $6.2M | $10.1M | $12.2M |

Cluster timelines at 40% MFU (405 PFLOP/s per 1024 GPUs): DS-V3-scale
pretrain = 94 days on 1024×H100, 376 days on 256×, 4.1 years on 64×.
ARCH-33B pretrain = 0.10 days on 1024× (2.5 hours) — compute is not
its constraint; data/RL/gates are. Add SFT+RL+evals: frontier labs
spend a large fraction of pretrain compute again on post-training;
budget +30-100% over pretrain as ESTIMATE allowance, unmeasured here.

### 3.4 (c) MTS Cloud slices (REPORTED-BY-OWNER, unverified)

30 BYN/day per 4GB slice, linear — REPORTED-BY-OWNER, no repo file,
no fetched price page (`research/NUMBERS.md:181-183`). A 4GB slice is
not a GPU and its TFLOP/s is unstated anywhere we can check, so **no
FLOP conversion is possible** and none is offered. The only honest
arithmetic is wall-clock extension in BYN: 1 slice × 30 days = 900 BYN;
4 slices × 30 days = 3,600 BYN (linear assumption, unverified). Do not
compare BYN/slice against $/GPU-hr until slice TFLOP/s + interconnect
are measured. FX conversion deliberately not done.

## 4. Architecture choices that maximize AA score per dollar

Each choice: AA mechanism + evidence status in repo. Refuted forms are
excluded from the recipe until their named gate passes.

| Choice | AA gain mechanism | Repo status |
|---|---|---|
| **Scale total params via MoE** (ARCH-BEST 33B/2.73B-active; Kimi reference 2.8T/104B → Index 47) | Knowledge capacity (Omniscience/HLE 25%) at fixed per-token FLOPs; coding/science tool-use depth | **PENDING gate F1/F2**: our only multi-expert measurement is negative (16exp top-2 −0.0011 BPB, inert 1-expert router grad 0) (`research/ARCH-BEST.md:129-135`, `ROUTER-INERT.md:12-32`). Admitted only if ≥1B-active isoFLOP pilot beats dense >0.01 BPB |
| **RL post-training (RLVR/GRPO) on verifiable tasks** | Largest lever on the 60 tool-use points + Science; frontier labs' Index gains concentrate here (effort variants: same weights, Index 43→64 Astra low→max, VERIFIED model page) | **PENDING test**: SFT proven (fix3 3/3), RLVR not run (`research/STACK.md:40`). Cheapest decisive test named in repo: GRPO ~200 steps + post-export delta |
| **Full-body SFT on chat/tool format** | Prerequisite for nonzero Index: zero-shot chat prompting scores 0 without it | **MEASURED**: `trainable="all"` fixed format where frozen slice could not (`research/NUMBERS.md:141-142`) |
| **Long-context compression (CSA/HCA+KDA)** | GDP.pdf (5%) + Briefcase long-file tasks; 4M stream beats 1M windows structurally | **PENDING gate F3**: plug-in compression FAILED (relerr 0.69-0.92 vs ≤0.05); needle 0/20 @256k today (`research/NUMBERS.md:91-96`). Trained-from-scratch only; builders do not exist yet |
| **Best-data mix scaling** (FineWeb-Edu/DCLM/code/math, BEST-DATA shares) | Base capability under all components; SmolLM2 ablations show edu-filtered web wins MMLU/ARC-class evals | **MEASURED supply, PENDING scale**: 1-epoch pools sized (`research/BEST-DATA.md:9-16`); BPB projection C600 central 0.698 (`research/SCALING-LADDER.md:140`) |
| **Speed: CUDA graph, batching, speculative/MTP** | Does not move Index; moves cost/task + time/task columns and agent-per-dollar | Graph **MEASURED** 13.1x (18.4→241.8 tok/s). MTP local form **REFUTED at 17.8M** (acceptance 2.87-10.84% vs 40% gate, +137% step time; `research/ARCH-BEST.md:288`); admitted only past gate F10 at ≥200M |
| **Price/token: ternary export + small active path** | Cost/task column; 33B ternary exports 8.6GB vs 66.7GB bf16 (arithmetic, `research/ARCH-BEST.md:435`) | Export **ESTIMATE**; ternary parity gate F7 unmeasured at our scales (parity cited only ≥1.3B/100B tok, `research/SPARSE-35B.md:41`) |
| **Loops / MoR elastic compute** | Test-time scaling would help Science/Coding if dominant | **REFUTED for pretrain** on real text (`research/ARCH-BEST.md:283`); OFF. Midtrain/SFT arm only behind dominance gate F9 |
| **JEPA planning auxiliary** | None demonstrated | **REFUTED forms**: faithful gate fails, d6 at chance (`research/ARCH-BEST.md:336-343`). Weight 0, params absent until F6 (a)-(d) all pass. NOT in top-1 recipe |

Reading: the AA-max recipe is boring at the top — scale (MoE-gated),
data (BEST-DATA), SFT (proven), RL (pending test), long-context
(trained-from-scratch, gated). Our distinctive mechanisms (loops,
JEPA, plug-in compression) are exactly the ones refuted locally.
They must not be smuggled into a top-1 claim.

## 5. Two honest targets

### 5.1 Absolute top-1 (Index 65+)

Required, in order (ESTIMATE ranges, arithmetic §3):
1. Pretrain at ≥ DS-V3-derived 3.29e24 FLOP, plausibly 3-10x that for
   2026 frontier parity (top-5 compute undisclosed; Kimi open-weights
   #1 at 104B active scores 47, so Index 65 sits above even a
   2.8T-total open model — proprietary labs are not publishing the
   multiplier, and neither are we guessing one).
2. RL/SFT at frontier scale on top of it (+30-100% compute allowance).
3. An API endpoint AA can benchmark (they benchmark endpoints, not
   weights — methodology Scope, VERIFIED).

Cost at DS-V3 floor alone: **$6-15M** rental (2.3M GPU-hr @40% MFU ×
$2.69-5.27, VERIFIED prices) or 3,583 years local. At 3-10x floor:
$20-150M and 9-38 months on 256-1024×H100. Timeline on 1024×H100
for the floor pretrain: 94 days.

Probability, plainly: **negligible at any budget this project has
discussed, and low even at $10M+.** Three independent reasons, any one
sufficient: (a) the target moves (top-5 all released Sep-Dec 2026;
65 today is not 65 at delivery); (b) the gap is data+RL+org-scale,
not just FLOPs — our measured base is at chance on synthetic
arithmetic; (c) every distinctive mechanism that could beat scale
economics (loops, JEPA, plug-in CSA) is locally refuted pending
gates. Spending DS-scale money without first passing F1 (MoE pilot)
and the RL test would buy a frontier-sized model with unproven
post-training — the expensive way to learn the same lesson.

### 5.2 Per-category top-1 achievable now-ish

| Category | Current gap (measured) | Experiment that closes it (named gate) |
|---|---|---|
| Intelligence-per-byte | Density 20.5/GB @191M measured point (`research/NUMBERS.md:197-198`); projected 8.8 @600M. Frontier export bytes undisclosed — this category has no AA counterpart, ours to define | C600 pretrain (17.2d local) then export-audited BPB (gate: ≤0.85 same-bytes @≤60MB, `research/NUMBERS.md:234`) |
| Intelligence-per-dollar | No Intelligence number exists to divide. Local decode $0.060/1M token (assumed-power arithmetic) is 10-660x under API prices at incomparable quality | First needs an Index-component score at all: run 50-task heldout pass@1 + same-bytes BPB on C600 ckpt; then RLVR decisive test |
| 4M context | Design 4M stream scoped; retrieval 0/20 @256k measured | CSA/HCA trained-from-scratch builder + corrected NIAH (gate F3: ≥18/20 @256k, `research/NUMBERS.md:229`) |
| Agent-per-dollar | TB 0/21 real; 3/3 synthetic N=3; 50-task heldout set exists unrun as headline (`research/NUMBERS.md:136-140`) | Run fix3 harness on all 50 heldout identities (gate: ≥20/50 pass@1 ≤$0.10/task, `research/NUMBERS.md:231`) — zero new builder work |

These four are winnable because the denominators (bytes, local BYN,
stream tokens, synthetic tasks) are ours. None requires beating
Anthropic/OpenAI/Google at their own game.

## 6. Decision list for owner

Budget tiers → expected AA position. Position estimates are anchored
guesses (ESTIMATE), derived from leaderboard anchors in §1: tiny
models score 2-6, Kimi 104B-active scores 47, frontier scores 59-65.
No tier below DS-scale credibly reaches the top half.

| Tier | Spend / wall | Buys | Expected AA position (ESTIMATE) |
|---|---|---|---|
| **$0 local** | C600 pretrain 17.2d bare (30.1d with loops — loops OFF per §4, so 17.2d) + SFT | First exportable base at SmolLM2-135M-class BPB projection (0.698 central, unmeasured); gates for density/context/agent categories | Unranked-to-bottom if submitted today (no format/RL; chance-level synthetics). After SFT+50-task eval: measurable in bottom decile, Index est. 0-10 |
| **Rental slice days** | MTS slices REPORTED-BY-OWNER 30 BYN/day/4GB (unverified, no FLOP conversion) or RunPod H100 pods $2.69-4.39/hr VERIFIED | Wall-clock parallelization for gates F3 (CSA training), F1 (MoE pilot), 50-task eval — procurement, not capability | No Index change by itself; buys gate answers 10-50x faster than serial local |
| **Cluster days-weeks** | ARCH-33B pretrain 2,420 GPU-hr ≈ $7-13k @40% MFU (94 days→2.5h on 1024×; realistically 64x = 1.6 days) + RL test | 33B-total/2.7B-active checkpoint IF F1/F2 pass; first honest AA-style subset scores | Bottom-half at best: est. Index 10-30 (anchor: models at this active scale with full SFT/RL sit there; ours unproven). Still 35+ points below top-1 |
| **Cluster months ($M)** | DS-V3-floor pretrain + frontier RL: $6-15M floor, $20-150M at 3-10x | A frontier-class model. Top-1 still not assured (moving target, undisclosed multipliers, org/data gap) | Top-10 contention possible at multi-$10M spend with proven RL; top-1 probability remains low (§5.1) |

Recommended sequence (cheapest information first): (1) 50-task
heldout + C600 local run — defines every per-category denominator;
(2) RLVR decisive test + F1 MoE pilot on rented hours — two gates
that decide whether the recipe in §4 is real; (3) only then price a
cluster. Buying tier 4 before tiers 1-2 pass spends $10M-scale money
to learn what a $100 pilot answers.

## Unverified / not-public list

- Top-5 params, training FLOPs, data mixes: undisclosed (AA `-`,
  labs silent). DS-V3 FLOPs derived 3.29e24, not paper-stated.
- Brief's "2.664e24 published": NOT VERIFIED (see §3.1 correction).
- Our Intelligence Index, MMLU/GPQA/Omniscience/HLE, prefill tok/s,
  50-task pass@1: NOT MEASURED today.
- MTS 30 BYN/day/4GB: REPORTED-BY-OWNER, unverified, no FLOP rate.
- RunPod 1024-GPU cluster price: not listed (64 max on page;
  reserved = contact sales). $5.27 is the listed ≤64-GPU cluster rate.
- H100 BF16 peak 989 TFLOP/s: spec-sheet ESTIMATE input to MFU math.
- Local $/1M figures: arithmetic on ASSUMED power, not metered.

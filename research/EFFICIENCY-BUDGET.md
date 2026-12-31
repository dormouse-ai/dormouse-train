# Efficiency-multiplier budget: Astra-class quality at 10–100× less compute?

Date: 2026-12-12. Docs/arithmetic only. No code, no training, no commit.

Question: can this architecture plausibly reach Astra-class axis quality at
10–100× less compute than frontier, and which multipliers actually multiply?

Short answer: **no at 100× on any quality axis; at 10× only on narrow
$/$-per-task and scoped-context-bytes axes, not on absolute capability.**
Measured-only product is ×1.13. Plausible (measured + pending, haircut)
product is ×2.2 central, ×4.5 at the optimistic end — versus a naive dense
baseline, and most of that stack is already inside the frontier recipe, so
the *incremental* edge over frontier is roughly ×1.1–1.5. The shortfall to
10× is a factor ~4.5 (central) to ~2.2 (optimistic end); to 100× it is
~45–90×. Details and receipts below.

## 0. Anchors (picked one, shown both where they differ)

**Frontier FLOP anchor (picked): DeepSeek-V3 derived 3.29e24 FLOP.**
Inputs VERIFIED from the primary paper (arXiv:2412.19437, fetched this
session): 671B total params, 37B active/token, 14.8T tokens, 2.788M H800
GPU-hours full training (2.664M pretraining, paper Table 1). The paper does
not state total FLOPs; 6·37e9·14.8e12 = **3.29e24** is DERIVED arithmetic
(MoE active-param convention), not paper-stated (`NUMBERS.md:207-211`).
The H800-hour form of the same anchor: 2.788M H800-h total, i.e. 278,800
H800-h at 10× less and 27,880 H800-h at 100× less. Implied per-H800 rate:
3.29e24 / (2.788e6 h · 3600 s) ≈ **327 TFLOP/s per H800** (DERIVED).
Our local anchor is 29.10 TFLOP/s median (6·N·25,343.9 tok/s, steps >1000,
`SCALING-LADDER.md:14`) — an 11.3× per-GPU throughput gap. That gap is a
wall-clock/$ lever (ledger B), **not** a FLOP lever: FLOPs are hardware-
independent, GPU-hours are not. Do not mix the two ledgers.

**Astra anchor: GPT-6.3 Astra, VERIFIED primary**
(https://openai.com/index/introducing-gpt-6-3-astra, fetched this session):
Terminal-Bench 4.1 67.3% at $4.40/task; AA Intelligence Index v5.0.2 64.0;
Vals Index 71.7% at $15.94; persistent mode 78.5% vs 67.3% (max effort) on
internal 24h-budget math; API $8 input / $0.40 cached / $40 output per 1M;
serving speed "+25% vs 6.2" (relative only); native audio-as-tokens and
joint video-frame encoding (qualitative, no rate). **UNKNOWN / undisclosed
in the primary: parameter count, training tokens, training FLOPs,
GPU-hours, context length, export size, absolute tok/s.** Therefore no
Astra FLOP number exists to divide by; this budget uses the DS-V3 derived
anchor as the *proxy* for Astra-class quality. If Astra-class training
compute exceeds DS-V3's (undisclosed, plausibly yes), every required
multiplier below is a lower bound and every shortfall is understated.

Note on naming: the earlier GPT-6 Astra (non-6.3) page shows $10/$50 —
a different model generation; not used here. The 6.3 page above is the
anchor, consistent with `NUMBERS.md:11-18` and `ARCH-BEST.md:15-34`.

**Local base rate.** 191M dense-family anchor: 29.10 TFLOP/s median,
25,344 tok/s, BPB 0.9527 last-20 median at 1.2B tokens (0.9432 at 1.9B,
`SCALING-LADDER.md:14-18`). Ladder Chinchilla compute C=120N²: 191M 4.39e18
(41.9 h bare), 600M 4.32e19 (412 h), 1.3B 2.03e20 (1,936 h)
(`SCALING-LADDER.md:50-56`). Even the 1.3B rung is 8× fewer FLOPs than
SmolLM2-135M's overtrained run (C≈1.62e21) — scale, not a multiplier, is
the first-order term in every gap below.

## 1. Multiplier ledger (training-FLOP / quality-per-FLOP levers)

Baseline for every multiplier: our own naive dense recipe — bf16-class
training at 32k vocab, packed docs, no MoE, no quality-filtered/deduped
mix beyond owned rows, fixed compute. "Multiplier" = quality-equivalent
FLOPs saved (or tok/s gained at equal quality) vs that baseline.
Status: MEASURED (repo/journal) / PENDING (paper range, local gate open) /
REFUTED-locally (local measurement negative at current scale).

| # | Lever | Mechanism | Multiplier range + SOURCE | Overlaps with | Status |
|---|---|---|---|---|---|
| 1 | Sparse MoE active/total | 37B-class sparse activation: total params ≫ active params/token; quality per active FLOP at ≥1B active | Literature direction positive at scale, but no scalar in repo citations; repo's own sufficient-scale target: 2.55× fewer active FLOPs/token (5,464 vs 13,943 MFLOP, `ARCH-BEST.md:437`) gated by F1. Param-ratio upper bound (DS-V3 671/37 = 18.1×, VERIFIED inputs) is **not** a quality multiplier. Local: widened dense beats MoE by 0.4975 BPB@800 (3.1078 vs 3.6053) with router grad exactly 0 (`ARCH-BEST.md:109-111`, `MOE-VS-DELTA.md:217`); only multi-expert arm: 16 experts top-2 = −0.0011 BPB for ×1.5–2 step time, classified a loss (`SPARSE-35B.md:42`, `ROUTER-INERT.md:61-71`). Net range: **≤1.0 at 191M (measured loss) to ~2.55 target at ≥1B active (unproven)** | MoR/elastic (#5: both adaptive-compute routing); fp4 (#4: MoE ragged shapes add dense fallbacks) | **PENDING at scale; REFUTED-locally at 191M** |
| 2 | Data quality / dedup | Filtered+deduped mix (FineWeb-Edu/DCLM-class) raises quality per token at fixed tokens | Published ablations are absolute scores, not scalars: SmolLM2 350B ablation best-on-Edu-benchmarks for FineWeb-Edu (`BEST-DATA.md:141`); Nemotron HQ +5.6 MMLU at same tokens (`BEST-DATA.md:143`). Our ×1.52 dedup+filter claim is **UNVERIFIED** — no primary artifact found; re-measure on build, do not bank (`NEXT-MODEL-DATA.md:122-128`). Agent MinHash keep-rates (18.9% sort / 3.0% edit, `BEST-DATA.md:209`) are template-diversity facts, not pretrain multipliers. Banked range: **1.0 today to 1.52 unverified claim** | Vocab (#3: corpus-match part of the fertility gain is tokenizer retraining on the filtered mix); MoE (#1: cluster-specialised shards need the deduped pool) | **PENDING** (1.52 explicitly not banked) |
| 3 | Vocab 64k fertility | Larger BPE vocab → fewer tokens/byte → fewer FLOPs per byte at fixed byte coverage | **−11.25% tokens vs shipped 32k on final-mix heldout** (gate ≥10% pass, aggregate 5,463,135 vs 6,155,388 tokens on 22.3 MB, `TOKENIZER-FINALMIX.md:8-13,54-56`) ⇒ **×1.127** byte-compute. Decomposition: pure-vocab −4.91% ⇒ ×1.052; corpus-match −6.66% (`TOKENIZER-FINALMIX.md:59-60`). Hard15 headline −11.01% ⇒ ×1.124 (`TOKENIZER-64K-DECISION.md:85`). Caveat: fertility ≠ BPB; no quality claim licensed (`TOKENIZER-FINALMIX.md:13`) | Data (#2: corpus-match component); every per-token lever (fewer tokens shrinks their absolute base, not their ratio) | **MEASURED** (only banked lever) |
| 4 | fp4 training stack | FP4 GEMMs fwd+bwd replace bf16 backward; non-GEMM step (55% of step, `SPEED-100K.md:33-36`) caps the gain (free-GEMM ceiling ×1.54) | Whole-step measured: **×1.03 @8192, ×1.075 @16384** (both-arm, G2 FAILS ≥1.2 gate, `SPEED-100K.md:123-126`); combined stack (graph+fp4dw+MoE fix+16384) **×1.289** same-window (`SPEED-100K.md:447`) but Δeval@499 +0.61 FAILS quality gate (`SPEED-100K.md:456-459`); 2000-step dw gate FAILS literal \|Δeval\|≤0.02 (dw-better direction, contaminated pair, no cliff; dw fix proven at unit level, `SPEED-100K.md:676-746`); GPU1 dw-only 2000-step arm was *slower* (13,873 vs 15,342 tok/s, `SPEED-100K.md:692-695`). Usable range: **×1.03–1.29 speed, quality PENDING** | MoE (#1: ragged padded windows were the dw dense-fallback source); vocab (#3: multiplies tok/s on the shrunken token stream) | **PENDING** (speed MEASURED, quality gate open) |
| 5 | Elastic / MoR test-time compute | Per-token recursion-depth routing + KV sharing (MoR); compute follows difficulty | Literature: MoR isoFLOP Pareto win at 135M–1.7B, lower NLL at equal 16.5e18 FLOPs (paper Table 3, via `FRONTIER-IDEAS.md:296-300`) — Pareto, no scalar multiplier published in repo citations; design-target cost band 1.2–1.5× FLOPs/token is a cost, not a gain (`FRONTIER-IDEAS.md:309-310`). Local: router collapsed @300 steps (exit@1 = 100%, mean passes 1.0 at every depth, oracle shows no headroom, `RESEARCH-IMPROVE.md:403-406`); elastic-loop gates FAIL at seed 0 (`RESEARCH-IMPROVE.md:425-430`); production loops REJECTED for pretrain on real text (`ARCH-BEST.md:283`). Plausible range used below: **1.0 banked to ~1.3 assumed** (ASSUMPTION, paper has no scalar) | MoE (#1: both spend routing compute); latent (#6: both compress positions) | **PENDING** (local form collapsed; decoupled rerun designed, `RESEARCH-IMPROVE.md:411-420`) |
| 6 | Latent-step training | Train on paragraph latents (29.6 tok/slot measured) instead of tokens | Reconstruction FAILED: token top-1 10.6% vs 30% gate (`LATENT-COMPRESS.md:104-112`); toy A/B +0.44 BPB at equal wall clock (`LATENT-COMPRESS.md:123-128`). Projected Amdahl 3.11× @E=1 (…6.98× @E=4, 11.9× ceiling) is **invalid-until-gate** — the cheap decoder it assumes is exactly what failed (`LATENT-COMPRESS.md:151-158`). Multiplier today: **1.0** | Vocab (#3: position-count product 33.3× is not wall-clock, `LATENT-COMPRESS.md:163-164`); elastic (#5) | **REFUTED-locally** (current form) |
| 7 | Tokenizer/packing/sequence efficiency | pack_docs document packing | **Excluded: ×1.0 vs baseline.** Packing is already in the baseline (batch 1 × pack_docs 4 × seq 2048 = 8,192 tok/step, `SCALING-LADDER.md:40-41`) and already in DS-V3 (§4.1 document packing, VERIFIED paper text). Counting it again would double-count. | Everything (it is the denominator) | **MEASURED-in-baseline, excluded** |
| 8 | Ternary serving density | ~2.06 bits/param export; batch-1 decode is bandwidth-bound → fewer bytes/token read | Inference only (ledger B, §2). Quality tax: parity only at ≥1.3B params / 100B tokens; <600M pays +0.23–0.33 nats (`ARCH-BEST.md:358-363`) | MoE (#1: 96.7% of sparse params are paged experts, density-anti by construction, `SPARSE-35B.md:290-296`) | **MEASURED as cost arithmetic; quality gate F7 open** |
| 9 | Rental / price arbitrage | Cheaper GPU-hours (MTS slices, local electricity) | $ only (ledger B, §2). FLOP multiplier: **1.0 by definition** — price never changes FLOPs. MTS 30 BYN/day/4GB slice is REPORTED-BY-OWNER, no repo file, no FX conversion (`NUMBERS.md:181-183`) | fp4/hardware throughput (wall-clock, not FLOPs) | **REPORTED, unverified** |

RLVR note (not a ledger row, because it is post-training recipe, not
pretrain efficiency): GRPO-class post-training is the largest known
reasoning lever per training FLOP in the literature scan (DeepSeekMath 7B
51.7% MATH, `FRONTIER-IDEAS.md:320-326`), but generation rollouts cost
~5–20× an SFT pass (`FRONTIER-IDEAS.md:333-334`) and frontier labs already
spend it. It moves the reasoning axis, not the pretrain-FLOP budget; priced
in §4.

## 2. Separate ledgers (never mixed into FLOP multipliers)

**Ledger B1 — inference $/token (ternary density).** Decode at batch 1 is
bandwidth-bound: tok/s ceiling ∝ 1/(bytes read per token). Ternary export
at 2.0625 bits/param = 0.258 B/param vs bf16 2 B/param ⇒ **7.76× fewer
bytes/token** (arithmetic; repo ruler: 33B sparse export 8,594 MB vs
66.7 GB bf16 dense at same total params = 7.8×, `ARCH-BEST.md:435`).
Against an *assumed* int4 frontier export (0.5 B/param, ASSUMPTION —
frontier export precision is UNKNOWN, `NUMBERS.md:190-192`) the ratio is
only **1.94×**. Against DS-V3-class serving the honest comparison is
active-bytes: our 33B column reads 5.46 GB bf16-equivalent active vs
13.94 GB for its 7B dense-equiv (2.55×, `ARCH-BEST.md:437`) — gated by the
same unproven MoE pilot (F1/F2). Quality tax applies (§1 row 8). This
ledger buys $/token and export MB. It buys zero training FLOPs.

**Ledger B2 — $/GPU-hour (rental).** DS-V3 paper assumes $2/H800-h rental
(Table 1, VERIFIED) ⇒ $5.576M full training at that rate. MTS slices at
30 BYN/day/4GB are REPORTED-BY-OWNER with no repo artifact and no FX
conversion attempted (`NUMBERS.md:181-183`); no $/FLOP or $/token figure
is derived from them here. Local-electricity arithmetic (ASSUMED 0.35 kW ×
$0.15/kWh, not metered): $0.060/1M decode tokens at batch 1 — at
incomparably lower quality, so not a capability win (`NUMBERS.md:174-180`).
Procurement scales wall-clock for bets; it is not a mechanism
(`NUMBERS.md:271-272`).

## 3. Product computation

**Method.** Multipliers compose multiplicatively only if independent.
They are not: vocab↔data share the corpus-match term, MoE↔MoR both spend
routing compute, fp4 is capped by the 55% non-GEMM step. Discounting:
log-domain additivity with a correlation haircut —

  plausible = exp(h · Σ ln mᵢ),  h = 0.7 (ASSUMPTION)

i.e. 30% of the summed log-gains are assumed redundant. h=0.7 is stated,
not measured; §3 sensitivities show h=0.6 changes the answer by <15%.

**Evidence-only product (MEASURED levers only, quality-gated).**
Non-overlapping subset: {vocab headline ×1.127}. fp4 speed is measured but
its quality gate is open, so it is excluded from the quality-gated
product and shown separately:

- Evidence-only = **×1.13** (vocab alone; matches the prior honest
  accounting ×1.124 on hard15, `LATENT-COMPRESS.md:160-162`).
- Speed-only incl. fp4 low end: 1.127 × 1.03 = **×1.16**.
- Speed-only incl. fp4 confounded stack high end: 1.127 × 1.289 = **×1.45**
  (quality-failed config; do not bank).

**Plausible product (MEASURED + PENDING, paper ranges, haircut).**
Point estimates (each the conservative end of its §1 range, overlaps
removed by using pure-vocab for #3):

| lever | point | basis |
|---|---:|---|
| vocab (pure-vocab part only) | ×1.052 | −4.91% same-sample (`TOKENIZER-FINALMIX.md:59-60`) |
| data quality/dedup | ×1.30 | discounted from unverified ×1.52 claim toward published-filter direction (`BEST-DATA.md:141-143`); ASSUMPTION |
| MoE | ×1.55 | below repo 2.55× target (`ARCH-BEST.md:437`), above local ≤1.0; ASSUMPTION pending F1 |
| fp4 stack | ×1.15 | log-mid of measured 1.03–1.29 (`SPEED-100K.md:123,447`) |
| MoR/elastic | ×1.30 | ASSUMPTION from Pareto literature; no scalar in paper via repo (`FRONTIER-IDEAS.md:296-300`) |
| latent | ×1.0 | refuted today (`LATENT-COMPRESS.md:111-112`) |

Raw product = 1.052·1.30·1.55·1.15·1.30 = **×3.17**.
Haircut (h=0.7): 3.17^0.7 = **×2.24 central**.
Range: low ends (data 1.0, MoE 1.0, MoR 1.0, fp4 1.03) ⇒ raw ×1.08,
haircut **×1.06**. High ends (vocab headline 1.127, data 1.52, MoE 2.55,
fp4 1.29, MoR 1.5) ⇒ raw ×8.45, haircut **×4.45**.
Sensitivity: h=0.6 ⇒ central ×2.00. Using headline vocab instead of pure:
central ×2.35. Conclusion is insensitive to these choices.

**The frontier-overlap discount (load-bearing).** The product above is
vs *our naive dense baseline*. DS-V3 already banks MoE sparsity (37B
active), FP8 training (the fp4 analogue), document packing, and a
quality-filtered 14.8T-token mix (all VERIFIED in the paper). Astra-class
frontier likewise banks RL + test-time compute (persistent mode,
VERIFIED). Levers the frontier already uses cancel in a vs-frontier
comparison: incremental-vs-frontier ≈ vocab-pure ×1.05 × (fp4-vs-FP8
residual ~1.0–1.15) × MoR-if-proven ~1.0–1.3 ≈ **×1.1–1.5**. Re-deriving
the frontier's own stack is not an efficiency edge over the frontier.

## 4. Required vs available

Required multiplier to match Astra-axis quality (DS-V3-anchor proxy) at
10× / 100× less FLOPs: **10× / 100× quality-per-FLOP vs the frontier
recipe itself** (budgets 3.29e23 / 3.29e22 FLOP; 278,800 / 27,880 H800-h).

| | vs naive baseline | vs frontier (incremental) | shortfall to 10× | shortfall to 100× |
|---|---:|---:|---:|---:|
| Evidence-only | ×1.13 | ~×1.05 (vocab pure) | ~9× | ~95× |
| Plausible central | ×2.24 | ~×1.2 | ~4.5× (vs baseline product) / ~8× (incremental) | ~45× / ~80× |
| Plausible optimistic end | ×4.45 | ~×1.5 | ~2.2× / ~7× | ~22× / ~65× |

Even granting every pending lever at its optimistic end *and* comparing
against our own naive baseline (the most generous framing), the stack
reaches ×4.5 — less than half of 10×, and 22× short of 100×. Against the
frontier's actual recipe the gap is worse. **10×: not reachable on
absolute-quality axes. 100×: not reachable anywhere quality is measured**
(scaling alone forbids it: matching 14.8T tokens of frontier data at
100× less compute would need ~100× quality per token, and no lever in
§1 is within an order of magnitude of that).

## 5. Verdict per axis

| Axis | 10× less FLOPs? | 100× less? | Binding lever / reason |
|---|---|---|---|
| Absolute knowledge / reasoning (MMLU/GPQA/MATH-class breadth) | **No** | **Never** | Data scale + params + RL. 14.8T frontier tokens vs ≤26B at our largest ladder rung = 569× less data before any multiplier; repo states this plainly: architecture alone does not fix a data/RL gap (`ARCH-BEST.md:443-447`); absolute breadth is IMPOSSIBLE at our scale (`NUMBERS.md:237-241`). No measured MMLU/GPQA for ours exists (`NUMBERS.md:24`). RLVR moves narrow reasoning slices, not breadth, and frontier spends it too. |
| Agent (real Terminal-Bench parity) | **No** | **Never** | Verifiable-reward rollout cost (5–20× SFT FLOPs, `FRONTIER-IDEAS.md:333-334`) + frontier TB 67.3% VERIFIED vs our 0/21 measured (`NUMBERS.md:28`). |
| Agent (narrow synthetic slice, $/task) | **Plausible** | No | Format learning is MEASURED (fix3 3/3, N=3, `NUMBERS.md:253-255`); a ≥20/50 held-out pass@1 gate at ≤$0.10/task is the closable niche (`NUMBERS.md:231`). This is a $/task axis (ledger B), not absolute TB parity. Binding: held-out identity count, not FLOPs. |
| Long-video cost ($/answer, synthetic hour-QA) | **Plausible (niche only)** | No | Joint frame encoding is VERIFIED qualitatively for Astra with no rate (UNKNOWN tokens/s); our budget arithmetic is 505,800 tok/h ⇒ 1 h AV in one 4M stream (`ARCH-BEST.md:438`), gated by F4 recall ≥0.90 — currently unmeasured, vision gate failed at smoke (`ARCH-BEST.md:448-451`). Real LVBench parity NOT claimable until a video-trained ckpt exists (`NUMBERS.md:240-241`). Binding: AV token rate × needle recall. |
| Context (scoped-stream bytes) | **Plausible on bytes; No on quality** | Bytes yes; quality never (today) | Structural bytes axis is real: 196 MiB VRAM + 2.44 GiB off-GPU at 4M vs tens of GB full-KV (`ARCH-BEST.md:436`). But retrieval quality is measured 0/20 @256k (`NUMBERS.md:26`); plug-in CSA/HCA MEASURED FAIL, only trained-from-scratch counts (`NUMBERS.md:256-262`). Binding: needle recall ≥18/20 @256k gate. Bytes without recall is not context quality. |
| Inference cost / export density ($ axis) | **Yes (ledger B)** | **Plausible on bytes only** | Ternary 7.76× fewer decode bytes vs bf16 (1.94× vs assumed int4) at ≥1.3B/100B-token parity regime; tax +0.23–0.33 nats below 600M (`ARCH-BEST.md:358-363`). Density is ours to lose; no frontier byte count exists to beat (`NUMBERS.md:31`). This never converts to training-FLOP capability. |

## 6. Falsification: cheapest measurements that move a multiplier

Each ≤1 GPU-h on rented/local hardware; gates pre-registered in repo.

1. **MoE live-router pilot (moves #1 PENDING → MEASURED or REFUTED).**
   Paired 800-step dense-vs-MoE arms at 191M already cost 268–282 s/arm
   measured (`RESEARCH-IMPROVE.md:62-63`); rerun with a multi-expert
   top-k router + MissingReport grad counter from step 0: 2 arms ≈
   **0.16 GPU-h**. Pass = router grad >0 every block AND MoE beats dense
   twin by >0.010 BPB (F1/F2 shape, `ARCH-BEST.md:470-471`); else MoE
   stays REFUTED-locally and the plausible product loses its largest
   single factor (central ×2.24 → ~×1.7).
2. **Dedup on/off BPB A/B (moves #2 and the ×1.52 claim).** Two 800-step
   arms at fixed tokens, dedup+filter on vs off, same windows: ≈
   **0.16 GPU-h** (same 268 s/arm rate). Pass = ≥×1.3 effective tokens
   implied (BPB gap at fixed tokens), per the pre-registered re-measure
   (`NEXT-MODEL-DATA.md:250,389`); else ×1.52 is dead and data point
   estimate falls to ×1.0–1.15 (literature direction only).
   **Result 2026-12-12 (screening, `DEDUP-AB.md`): ×1.52 not supported on
   hard15.** Exact sha256 + repo MinHash (b8×r8) over the hard15 token
   stream found 0 exact and 53 near-duplicate 1024-token chunks in 6453
   scanned (0.82%); filling the fixed 6,553,600-token budget after dedup
   needs a pool of ×1.008, and sampled 50-gram duplicate density is 0.52%.
   The corpus is already upstream-deduped per source, so removing 0.8%
   duplicates cannot yield ×1.3–1.52 effective tokens. Paired 800-step
   arms (191M, seed 7, live-weight BPB@800): RAW 2.2688 vs DEDUP 2.6149
   (Δ+0.346, curves cross at 600; single-seed instability dominates the
   0.83% content difference, keep rate 99.2% excludes over-filtering).
   Banked dedup multiplier stays ×1.0. Not tested: dedup benefit on a raw
   undeduped pool; measure its pool multiplier at build before training.
3. **Decoupled-router MoR rerun (moves #5).** Full-horizon 4000-step run
   with router decoupled from backbone CE training (the named defect:
   joint training collapses to exit@1, `RESEARCH-IMPROVE.md:407-415`):
   4000 steps × 0.32 s ≈ 1,280 s ≈ **0.36 GPU-h** at 191M. Pass =
   ADAPT beats FIXED at matched mean passes by ≥5 pts @depth6 AND
   exit@1 ≤90% with r(depth, passes) > 0.3 (`RESEARCH-IMPROVE.md:416-418`);
   else elastic/MoR multiplier = 1.0 and central product → ~×1.9.

Runner-up (already spent once, contaminated): fp4-dw 2000-step paired
gate rerun with larger eval_batches or a non-excursing control —
0.31+0.35 = **0.66 GPU-h** measured walls (`SPEED-100K.md:692-695,755-757`);
passes only if \|Δeval@1999\| ≤ 0.02 with a resolvable eval, which would
promote #4 speed ×1.03–1.29 from PENDING to MEASURED-quality. Not in the
top-3 because fp4's ceiling is ×1.54 (55% non-GEMM) regardless — it
cannot close the 10× gap even if it passes.

## 7. What would have to be true (and is not claimed)

- A ≥4.5× quality-per-FLOP mechanism beyond the frontier's own stack
  (MoE + FP8 + filtered data + RL + test-time compute) would be needed
  even for the 10× target at the optimistic end. No such mechanism is
  measured in this repo; the latent-step candidate failed its gate (§1
  row 6) and TTT/MoBA remain literature bets with local failures
  (`FRONTIER-IDEAS.md:161-201`, `ARCH-BEST.md:283-284`).
- Astra's undisclosed training compute could make the required
  multipliers larger than the DS-V3-proxy figures in §4. All §4
  shortfalls are therefore lower bounds for Astra specifically.
- The honest claim available today is the one the repo already makes:
  same BPB-class result for ~1e5–1e6× fewer FLOPs is licensed only once
  the §1 decisive test passes at C600 (`NUMBERS.md:218-219`) — an
  efficiency-per-byte claim on narrow axes, not Astra-class parity at
  10–100× less compute.

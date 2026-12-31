# Top-1 under 3B: Artificial Analysis target spec

Date: 2026-12-12. Docs only. No code, no commit.

Labels: **VERIFIED** = fetched this session from the named primary URL;
**REPORTED** = secondary source (URL given); **MEASURED** = repo file cited;
**ESTIMATE** = arithmetic from stated inputs, formula shown. AA was reachable
this session (no timeouts); every AA number below is VERIFIED unless marked
ESTIMATED/REPORTED.

**Headline finding.** On the current AA Intelligence Index v5.0.2, very few
models with total params ≤3.0B have been scored at all. The strict ≤3.0B-total
leader is **LFM3-1.7B at 6**. The model AA headlines as the small-model leader,
Nanbeige4.3-3B at **15**, is **4.17B total** (3B non-embedding) and is excluded
by a strict total-params ≤3.0B rule. Both numbers define the target: beat 6
strictly, beat 15 to also beat the 3B-non-embedding branding class.

## 1. Who leads ≤3B today (AA Intelligence Index v5.0.2)

Index v5.0.2 = 9 evaluations: AA-Briefcase v1.1, AutomationBench-AA,
Terminal-Bench 4.1, FrontierCode-AA 2.0, AA-Omniscience v1.1, GDP.pdf,
HLE-Diamond, CritPt v2 (Hard Subset), Terminal-Bench-Science 0.1 **VERIFIED**
(https://artificialanalysis.ai/models and each model page below). It is
mostly text/agent/coding/science; no vision eval is in the v5 composite.

### 1a. Strict: total params ≤3.0B, v5-scored (VERIFIED, fetched model pages)

| rank | model | total params | Index v5 | context | $/1M in/out | output tok/s | released | subscores published by AA |
|---|---|---:|---:|---:|---|---:|---|---|
| 1 | LFM3-1.7B (Liquid AI) | 1.7B dense | **6** | 262k | $0.08 / $0.20 | 217 | 2026-10-27 | Briefcase 232; Omniscience acc 6.63%, non-halluc 91.57%; AutomationBench 7.0%; GDP.pdf 0.4%; HLE 3.8%; CritPt/FrontierCode/TB4.1 = 0.0% |
| 2 | K2 Horizon 0.9B (IFM) | 0.9B dense | **3** | 131k | none (self-host only) | not published | 2026-09-03 | Omniscience acc 7.10%, non-halluc 27.16%; GPQA Diamond 29.3% (listed, not a v5 component readout) |
| 3 | LFM3-VL-2B (Liquid AI) | 1.9B (incl. vision) | **2** | 128k | $0.10 / $0.50 | 227 | 2026-10-27 | Omniscience acc 8.73%, non-halluc 7.27%; MMMU-Pro 47%; TB/FrontierCode/GDP.pdf = 0.0% |

VERIFIED URLs: https://artificialanalysis.ai/models/lfm3-1-7b ,
https://artificialanalysis.ai/models/k2-horizon-0-9b ,
https://artificialanalysis.ai/models/lfm3-vl-2b ,
https://artificialanalysis.ai/leaderboards/models (leaderboard row values).

Median for the ≤4B open-weights class AA compares against: Index 4
(VERIFIED, same model pages). So LFM3-1.7B at 6 is only 2 points over the
class median; the bar is low because AA has v5-scored almost no ≤3B models.

### 1b. Borderline / excluded by strict total ≤3.0B (flagged separately)

| model | total params | Index v5 | note |
|---|---:|---:|---|
| Nanbeige4.3-3B | **4.17B** (3B non-embedding, dense, looped Transformer per AA/HF) | **15** | Excluded strict; the de-facto "3B-class" leader. 524k ctx, released 2026-12-10, Apache-2.0, text-only, reasoning. Subscores: Briefcase 893; Omniscience 19.10% / 72.89% non-halluc; AutomationBench 58.2%; FrontierCode 3.9%; GDP.pdf 9.2%; HLE 11.5%; TB4.1 9.6%; TB-Science 0.5%; CritPt 2.5%. 121k output tok/task (verbose). No API price/speed (self-host). VERIFIED https://artificialanalysis.ai/models/nanbeige4-3-3b and https://artificialanalysis.ai/articles/nanbeige4-3-3b-is-the-highest-scoring-open-weights-model-under-20b-total-parameters |
| K2 Horizon 3.7B | 3.7B | 8 | Excluded strict (>3.0B total). VERIFIED leaderboard row, same URL as §1a |
| Gemma 4 E4B (Reasoning) | total not fetched — UNVERIFIED here | 5 | Excluded pending total-params verification ("E4B" naming vs total is exactly the ambiguity this spec forbids) |
| MiniCPM5-15B-A2.5B | 15B total / 2.5B active MoE | 11 | Excluded: total >3B even though active <3B (brief rule) |
| NVIDIA Nemotron 3 Nano 4B | 4B | 2 | Excluded strict |

### 1c. AA-estimated, not v5-measured

- Llama 3.2 Instruct 3B (3.0B total): AA comparison pages show Index **6\***
  with an asterisk = estimated, not a direct v5 run. **REPORTED/ESTIMATED**
  (https://artificialanalysis.ai/models/comparisons/llama-3-2-instruct-3b-vs-phi-4-mini).
  Its model page lists 128k context and no direct v5 score.

### 1d. Different AA metric — do not mix: Progress Index v1 (tiny class)

AA's Progress Index v1 is an IRT estimate across all AA evaluations, **not**
the Intelligence Index. On https://artificialanalysis.ai/models/open-source/tiny
(VERIFIED, fetched): Nanbeige4.3-3B 281 (4.2B) > K2 Horizon 3.7B 239 (3.7B) >
LFM3-1.7B 229 (1.7B, 262k, $0.05 blended, 217 tok/s) > MiniCPM5-2B 222 (2.6B,
131k) > Granite 4.2 3B 196 (3.0B, 131k) > G9v3-3B 191 (3B, 131k) >
Qwen3.5 2B Reasoning 178 (2.3B, 262k) > LFM3-VL-2B 173 (1.9B, 128k).
Use: a ≤3B model not yet v5-scored (Granite 4.2 3B, Qwen3.5 2B) may already
have Progress-Index evidence of capability; absence of a v5 score is absence
of measurement, not absence of quality. AA's mobile benchmark set (BFCL /
IFBench / AA-Omniscience / GPQA / MATH-500, quantized ≤4-bit builds) is a
third, separate scoreboard **VERIFIED**
(https://artificialanalysis.ai/articles/mobile-phone-intelligence-inference):
at launch Nanbeige4.2-3B and LFM2.5-2.6B tied top at 63/100 average (16K cap);
Gemma 4 E4B scored within 2 points of Qwen3.5 9B. Not used for the §1a ranking.

### 1e. Candidates named in the brief with no usable AA v5 number (fetched or checked)

- SmolLM2 1.7B / SmolLM3 3B, Qwen2.5/Qwen3 small, Gemma 3 small, Phi-4-mini,
  DeepSeek R1-distill small, Mistral small (Ministral 3 3B): appear on the AA
  leaderboard / tiny pages with Index = "—" (not v5-scored) or no fetched
  total-params+score pair. **Not inventing scores for them.** Their published
  (non-AA) quality is covered in §2 where sourced.

## 2. What the leaders did

- **SmolLM2 (the recipe reference, not the current AA leader):** 1.7B trained
  on **11T tokens, ~2 epochs**, multi-stage, on FineWeb-Edu + DCLM + The Stack
  + new math (FineMath) and code (Stack-Edu/Python-Edu) sets; SmolTalk for
  SFT. **REPORTED** (HF model card + arXiv:2502.02737, via search this
  session: https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B ,
  https://arxiv.org/abs/2502.02737). Repo-side detail MEASURED in
  `research/BEST-DATA.md:141,162-165,172-174`: SmolLM2's own 350B-token
  ablation chose a 60/40 FineWeb-Edu/DCLM mass mix; math staged 0%→5%→10%→14%
  (anneal), gains concentrated in the anneal; code raised 10%→20% in stage 2,
  Stack-Edu 24% of anneal mix. SmolLM2-135M same-bytes BPB 0.678 on our heldout
  MEASURED (`research/NUMBERS.md:227`, via `research/BENCHMARKS.md:12-13`) after
  2T tokens (`research/SCALING-LADDER.md:58-62`).
- **Nanbeige4.3-3B:** dense 4.17B (3B non-embedding), looped Transformer,
  reasoning/agentic post-training, text-only **VERIFIED** (AA model page +
  article, URLs in §1b; looped architecture attributed by AA to the HF page).
  Training tokens / data mix: **NOT PUBLIC** in fetched AA pages — do not guess.
- **LFM3-1.7B / LFM3-VL-2B:** training tokens/data **NOT PUBLIC** in fetched
  AA pages. LFM3-VL-2B is the cautionary data point for §5: adding image/video
  input at 1.9B total scored 2 vs 6 for the text-only 1.7B sibling (different
  models, not a controlled ablation — directional only).
- **Data-quality approach (ours, from BEST-DATA):** FineWeb-Edu (Llama-3
  educational classifier, score≥3, 1.3T-token pool) + DCLM-baseline streamed,
  owned hard15 rows on top; math from owned Nemotron-CC-Math (license verify
  pending) / OpenMathReasoning (CC-BY-4.0); code from owned Stack-dedup +
  StarCoderData top-up; chat from Smol-SmolTalk (Apache-2.0, built for
  135M/360M). Shares at 191M design: web+math 72% / code 18% / chat 6% /
  agent 4% (`research/BEST-DATA.md:9-16,148-152`). Quality filtering is the
  lever SmolLM2's ablations actually measured (P in BEST-DATA §3.1).
- **Post-training / distillation — licensing constraint (hard gate):**
  distillation or SFT on a frontier teacher's outputs may violate that
  teacher's training-use terms. Rule for this program: use only
  license-verified permissive sources (Smol-SmolTalk Apache-2.0; OpenMath-
  Reasoning CC-BY-4.0; own generated/synthetic data with recorded provenance).
  Excluded in BEST-DATA and excluded here: OpenHermes-2.5 (no license,
  GPT-4-derived, `research/BEST-DATA.md:195`), DCLM-baseline for a production
  release claim (card: research use only, `research/BEST-DATA.md:142`),
  Nemotron-CC v2 family (NVIDIA internal-training-only terms,
  `research/BEST-DATA.md:143`). Verify teacher/output terms **before** any
  trace enters a mix; an unverified source is a blocked source, not a default.

## 3. Our starting point (repo measured, cited)

From `research/SCALING-LADDER.md` and `research/NUMBERS.md` (both 2026-12-12):

| anchor | value | label / source |
|---|---|---|
| Effective training rate | **29.10 TFLOP/s median** (6·191M·25,343.9 tok/s); 25,343.9 tok/s median, n=145,486 rows | MEASURED `SCALING-LADDER.md:13-14` |
| Clean BPB point | **0.9432 @1.9B tokens** (gate_base, pre-SFT); 0.9527 tail-median @1.2B tokens | MEASURED `SCALING-LADDER.md:18,29-31` |
| Decode (inference, 400M dense2) | 241.8 tok/s batch-1; 1,701 tok/s aggregate batch-16 | MEASURED `NUMBERS.md:150-152` |
| Agent | fix3 synthetic **3/3 pass@1, N=3** (csv/json/sort) — not AA-comparable; Terminal-Bench 4.1 official **0/21** | MEASURED `NUMBERS.md:129-135` |
| Knowledge/reasoning | ARC-Easy 24.0% = chance (n=200); two/three-digit addition 0/100; **MMLU/GPQA/MATH: NOT MEASURED** | MEASURED/NOT MEASURED `NUMBERS.md:24-25,51,283-284` |
| Long context | needle 0/20 @256k corrected harness; 4M is a scoped stream design, not verified retrieval | MEASURED `NUMBERS.md:91-96` |
| Prefill tok/s | **NOT MEASURED** | `NUMBERS.md:152-155` |
| Compute today | 6ND = 2.18e18 @191M×1.9B; ladder to 1.3B@26B = 2.03e20 | MEASURED/arithmetic `NUMBERS.md:212-214` |

Gap statement: we have no AA-comparable score at any size. The closest
comparable anchors are same-bytes BPB (ours 1.115 on the 50KB heldout for the
400M dense2 vs SmolLM2-135M 0.678, `NUMBERS.md:44-48` — different denominator
convention from the 0.9432 gate point; do not mix) and the SmolLM2 recipe's
published small-model quality in §2.

## 4. Compute arithmetic to top-under-3B (all ESTIMATE)

Formula: **FLOPs C = 6 · N_active · D** (dense: N_active = N_total).
Chinchilla point D = 20·N.

### 4a. Dense 3B tiers

| tier | N | D | FLOPs = 6ND |
|---|---:|---:|---:|
| Chinchilla | 3.0B | 60B (20×3B) | **1.08e21** |
| Overtrained (SmolLM2-style, lite) | 3.0B | 300B (100 tok/param) | **5.40e21** |
| Overtrained (SmolLM2-style, full) | 3.0B | 600B (200 tok/param) | **1.08e22** |

Reference: SmolLM2-1.7B's 11T is 6,470 tok/param — 30–100× beyond even the
600B tier. Our tiers are deliberately below that; §6 gates decide whether to
continue. (SmolLM2-135M at 2T = 14,800 tok/param, C≈1.62e21,
`SCALING-LADDER.md:50,58-59`.)

Wall time = FLOPs / effective rate. Local rate 29.10 TFLOP/s MEASURED (§3).
H100 assumption (stated): **300 TFLOP/s effective single-GPU** (range
250–350), i.e. ~30% MFU on ~989 TFLOP/s BF16 peak — an assumption, not a
measurement on our stack. 8×H100 assumes perfect scaling at 8×300 = 2,400
TFLOP/s aggregate (optimistic; comms overhead will worsen it).

| tier | local @29.10 TFLOP/s | 1×H100 @300 TFLOP/s | 8×H100 @2,400 TFLOP/s |
|---|---|---|---|
| 3B × 60B (1.08e21) | 10,309 h = **430 d** | 1,000 h = **42 d** (857–1,200 h @350–250) | 125 h = **5.2 d** |
| 3B × 300B (5.40e21) | 51,546 h = **2,148 d (5.9 y)** | 5,000 h = **208 d** | 625 h = **26 d** |
| 3B × 600B (1.08e22) | 103,093 h = **4,296 d (11.8 y)** | 10,000 h = **417 d** | 1,250 h = **52 d** |

Recomputed this session (python3 arithmetic on the stated inputs; matches the
table). Local training at 3B is not a plan at the 300B/600B tiers; it is a
430-day floor even at Chinchilla, before loop multipliers
(`SCALING-LADDER.md:46-48`: ×1.50–1.75 if looped passes are adopted).

### 4b. Sparse variant: 3B total / ~0.7B active MoE

At the dense-60B compute budget: D = 1.08e21 / (6·0.7e9) = **257B tokens**
(4.3× the dense token count, router/expert overhead ignored — ESTIMATE).
Honest tradeoff: our only local MoE measurement is a loss — widened dense
beat MoE by 0.4975 BPB @800 steps at 191M (3.1078 vs 3.6053) with router grad
exactly 0 (`research/ARCH-BEST.md:109-111`, `research/MOE-VS-DELTA.md` via
`research/RESEARCH-IMPROVE.md:469-470`). Literature (FRONTIER-IDEAS / ARCH-BEST
§2.2) expects sparse to win only at larger scale with a non-degenerate router.
Decision carried into §5: MoE is **gated by an isoFLOP pilot** (§5, gate F1),
not assumed. If 3B-total/0.7B-active wins the pilot, its serving advantage is
real (0.7B active vs 3B dense per token); if not, dense 3B stands and the
MoE token multiplier (257B) is spent on dense tokens instead.

### 4c. Dollars

H100 rental, VERIFIED fetched primary: Lambda pricing page
https://lambda.ai/pricing lists H100 PCIe $3.79/GPU/hr (1×), H100 SXM
$4.69/GPU/hr (1×), HGX H100 $4.59/GPU/hr (8× instance), and 1-Click Cluster
H100 $5.54–6.16/GPU/hr (16–256 GPUs). Secondary range REPORTED: ~$1.79/h
marketplace to >$11/h hyperscaler, median on-demand SXM ≈$3.49/h (Nov 2026
roundups via search). Arithmetic below uses Lambda VERIFIED $3.79–4.89/GPU/hr,
central $4.59. GPU-hours are invariant to 1-vs-8 packaging; dollars = GPU-h × rate.

| tier | GPU-hours (1×H100 @300 TFLOP/s) | cost @ $3.79–4.89/GPU-h | central @ $4.59 |
|---|---:|---:|---:|
| 60B | 1,000 | $3,790–4,890 | **$4,590** |
| 300B | 5,000 | $18,950–24,450 | **$22,950** |
| 600B | 10,000 | $37,900–48,900 | **$45,900** |

8×H100 wall time divides by 8 (§4a); GPU-hour total and cost are unchanged
before scaling-efficiency loss (add 10–25% for imperfect scaling — ESTIMATE).

**MTS Cloud slices:** owner-reported **30 BYN/day per 4GB slice —
REPORTED-BY-OWNER, unverified** (no repo file; `research/NUMBERS.md:181-183,285`).
No fetched verification of slice TFLOP/s, combinability, or full-chip
equivalence exists, so no day-count or $ figure is derived from it here.
Formula once measured: cost_BYN = 30 × n_slices × days, days = FLOPs /
(slice_TFLOP/s × n_slices). Memory floor for a 3B dense train at 8 B/param
(static, `SCALING-LADDER.md:71-88`) ≈ 24 GB before activations → ≥6×4GB
slices by capacity alone, if slices can be pooled at all. **Blocked:**
measure one slice's sustained TFLOP/s and pooling terms before budgeting.

## 5. Recipe to top ≤3B (maximize AA Index v5 at ≤3.0B total)

Target definition (DECISION): **total params ≤3.00B** (embeddings included),
because that is the strict reading; report non-embedding count alongside so a
Nanbeige-style 4.17B/3B-non-emb comparison stays honest. Secondary target:
beat Index 15 to lead the 3B-non-embedding class as well.

- **Architecture:** ARCH-BEST period-4 **[KDA, KDA, CSA, HCA]** (50% KDA /
  25% CSA / 25% HCA) scaled to 3B total (`research/ARCH-BEST.md:84-98`):
  KDA recurrent layers carry every token (O(1) state); CSA = sharp sparse
  retrieval (learned indexer, top-512 compressed entries + exact SWA);
  HCA = dense diffuse read. CSA/HCA must be trained from scratch (plug-in
  compression on the current checkpoint measured FAIL, relerr 0.69–0.92 vs
  gate ≤0.05, `research/NUMBERS.md:94-99`). Vocab **65,536** (65,504 BPE +
  32 reserved markers) per ARCH-BEST §3.1, fertility gate (≥10% fewer tokens
  vs 32k on final mix) still DECISION-pending (`research/ARCH-BEST.md:146-154`).
  Note the embedding cost at 65,536: factored rank-128 table ≈ 128·(65536+d)
  (`research/ARCH-BEST.md:51-54`) — cheap; a dense table at d=2560 would be
  168M params (5.6% of budget) — avoid.
- **MoE decision:** dense by default at 3B-active-equivalent budget. Switch
  to 3B-total/0.7B-active sparse **only** if the isoFLOP pilot (≥1B-active,
  §4b) beats its dense twin by >0.01 BPB with router grad >0 from step 0
  (ARCH-BEST gate F1, `research/ARCH-BEST.md:129-135`; our inert-router
  failure mode is MEASURED, `research/ROUTER-INERT.md` via ARCH-BEST §2.2).
- **Multimodal: text-only for the AA-target model (DECISION).** Param cost
  of our encoders is trivial — vision encoder 1,989,376 params @d=768
  MEASURED (`research/NATIVE-AV.md:73-76`), audio ≈2.24M ESTIMATE @d=2048
  (`research/ARCH-BEST.md:176-187`); both <0.2% of 3B even scaled out-proj
  256·d. The real cost is elsewhere: multimodal training tokens/data spend
  the same FLOPs budget, our vision learning gate **FAILED** at smoke budget
  (exact_val 0.0 both arms @2000 steps, `research/NATIVE-AV.md:77-85`), and
  the one fetched comparable (LFM3-VL-2B = 2 vs LFM3 text-only = 6, §1a/§1d)
  points the same way. AA Index v5 has no vision component (§1). Keep the
  encoder seam; ship text-only; add vision in a later checkpoint once its
  gate passes. (Contrast Gemma-4-class models that spend hundreds of M
  params on vision towers — that is their product choice, not an AA optimum.)
- **Data (scaled BEST-DATA, §2):** FineWeb-Edu + DCLM-baseline ≈70/30 inside
  the web stream; math 12% inside the web umbrella, staged late (anneal-heavy
  per SmolLM2, BEST-DATA §3.1b); code 18% (owned Stack-dedup + StarCoderData /
  Stack-Edu top-up); chat ≤6% from Smol-SmolTalk (pool-capped ~0.5B, excess
  to web); agent ≤4% seen, capped at ≤4 epochs over effective-unique pool,
  shortfall to web — never backfill with repetition (`SCALING-LADDER.md:194-197`).
  At 60B tokens: web+math ≈43B, code ≈11B, chat ≤0.5B unique, agent gated.
  All pools streamed (FineWeb-Edu pool 1.3T ≫ need); encode wall at measured
  152k tok/s single-stream ≈ 4.6 d @60B, sharded ÷~20 cores (ESTIMATE,
  `SCALING-LADDER.md:175-177`).
- **Post-training (legality-safe):** SFT on permissive verified sources only
  (§2 gate) + verifiable-task RLVR (exact-match checkers already in repo,
  `research/NUMBERS.md:71-76` — PENDING test, not a measured result).
  Reasoning traces: own-model self-distillation / licensed open sets
  (verify each); never frontier-teacher outputs without a training-use
  license on file. Format learning mechanism is MEASURED for full-body SFT
  (fix3, `research/NUMBERS.md:141-142`); quality at 3B is not.
- **Serving:** looped/KDA state + SWA window keep KV O(1)-ish by design
  (ARCH-BEST §2.1); export at ~2.17 bits/param → 3B ≈ 812 MB ternary-class
  ESTIMATE (formula `SCALING-LADDER.md:97-99`; bf16 inference ≈5.6 GiB).
  Decode speed at 3B is NOT MEASURED anywhere in-repo (241.8 tok/s is the
  400M dense2; do not extrapolate a claim).

## 6. Falsification gates (off-trajectory numbers)

Each gate is measured on our checkpoint vs a same-bytes/same-harness reference.
Failing a gate falsifies the top-1 trajectory at that stage; do not proceed
to the next tier on slogans.

| stage | gate (pass = on trajectory) | falsified if | reference |
|---|---|---|---|
| G0 pilot (isoFLOP, ≥1B-active) | sparse beats dense twin >0.01 BPB **and** router grad >0; else dense | MoE ≤ dense twin → sparse path dropped (ARCH-BEST F1) | `ARCH-BEST.md:132-135` |
| G1 pretrain 60B (Chinchilla 3B) | same-bytes BPB ≤ **0.68** on BENCHMARKS 50KB slice (and ≤0.75 Wikipedia extract) | BPB >0.70 @60B → below SmolLM2-135M-class efficiency at 50× its tokens-per-param-normalized compute; stop and diagnose data/arch before spending 300B | SmolLM2-135M 0.678 same-bytes MEASURED (`NUMBERS.md:227`); ladder central projection for 1.3B@26B already 0.612 (`SCALING-LADDER.md:141-142`, ESTIMATE) |
| G2 anneal + SFT | agent heldout ≥20/50 pass@1 (40%) on `data-agentic-special` heldout identities; TB4.1 >0% | <20/50 or TB4.1 = 0% with format verified → not agent-competitive (Nanbeige TB4.1 = 9.6% VERIFIED §1b) | `NUMBERS.md:231,250-255` |
| G3 AA-proxy eval | GPQA-Diamond-style and MATH-style proxies at/above LFM3-1.7B reference levels (HLE 3.8%, Omniscience acc 6.63% VERIFIED §1a); Omniscience non-hallucination ≥90% | proxies below the 1.7B incumbent after full post-training → Index 6 unreachable, let alone 15 | §1a model page |
| G4 AA submission | Index v5 > **6** (strict ≤3B-total lead) and > **15** (beats 4.17B Nanbeige) | ≤6 = not top-1 strict; ≤15 = not top of 3B-non-emb class | §1a, §1b VERIFIED |

Local eval suite (proxies, since AA-Briefcase/AutomationBench are private):
MMLU-Pro-style + GPQA-Diamond-style logprob/MC, MATH-500-style exact-match,
HumanEval-style code (exact test pass), IFBench-style constraint checks,
BFCL-style tool calling (640-task subset shape, AA mobile set §1d), plus the
in-repo agent 50 heldout identities (`research/NUMBERS.md:251-255`). Promotion
between G1→G4 requires the previous gate measured, not projected.

## 7. Blocked / unverified items

- AA has **not v5-scored** most ≤3B models (SmolLM2/3, Qwen small, Gemma 3
  small, Phi, R1-distills, Ministral 3 3B show Index "—"). The §1a ranking is
  over scored models only; unscored ≠ weak (§1d Progress Index).
- Training tokens/data for Nanbeige4.3-3B, LFM3-1.7B, K2 models: NOT PUBLIC
  in fetched AA pages. SmolLM2 11T is REPORTED (HF/arXiv via search), §2.
- Gemma 4 E4B total params: UNVERIFIED here; excluded until fetched.
- H100 effective TFLOP/s on our stack: ASSUMED 300 (250–350) — no in-repo H100
  measurement exists. 8× scaling assumed perfect (§4a).
- MTS slices: REPORTED-BY-OWNER 30 BYN/day/4GB, unverified; slice TFLOP/s
  and pooling unknown (§4c).
- Our MMLU/GPQA/MATH, prefill tok/s, 50-task pass@1: NOT MEASURED
  (`research/NUMBERS.md:283-284`). CSA/HCA builder kinds do not exist yet
  (`research/NUMBERS.md:98-99`) — architecture gate, not a quality claim.
- Distillation legality: per-source license/terms verification is a hard
  pre-condition (§2); no frontier-teacher traces assumed anywhere above.

## Sources (fetched this session unless marked)

- AA leaderboard: https://artificialanalysis.ai/leaderboards/models
- AA tiny/Progress Index: https://artificialanalysis.ai/models/open-source/tiny
- AA model pages: /models/lfm3-1-7b , /models/k2-horizon-0-9b ,
  /models/lfm3-vl-2b , /models/nanbeige4-3-3b
- AA Nanbeige article: https://artificialanalysis.ai/articles/nanbeige4-3-3b-is-the-highest-scoring-open-weights-model-under-20b-total-parameters
- AA mobile article: https://artificialanalysis.ai/articles/mobile-phone-intelligence-inference
- AA Llama-3.2-3B estimated score (comparison page): https://artificialanalysis.ai/models/comparisons/llama-3-2-instruct-3b-vs-phi-4-mini
- Lambda H100 pricing (VERIFIED): https://lambda.ai/pricing
- SmolLM2 11T recipe (REPORTED, HF card + arXiv via search):
  https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B , https://arxiv.org/abs/2502.02737
- Repo anchors: research/SCALING-LADDER.md , research/NUMBERS.md ,
  research/BEST-DATA.md , research/ARCH-BEST.md , research/NATIVE-AV.md

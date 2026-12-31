# Numeric scoreboard: us vs DeepSeek / GPT-6.3 Astra

Date: 2026-12-12. Docs only. No code, no commit.

Labels. External: **VERIFIED** = primary source fetched this session (URL given);
**REPORTED** = secondary source. Ours: **MEASURED** (repo file cited) vs
**PROJECTED** (repo arithmetic, never mixed in one cell). Chosen projected scale:
C600 (600M, D=12.0B Chinchilla tokens, `research/SCALING-LADDER.md:54,181-193`);
density shape A12 (~200M, `research/NEXT-MODEL-ARCH-v3.md:162-165`) where noted.

Primary URLs used:
- Astra announcement: https://openai.com/index/introducing-gpt-6-3-astra
- Astra API model page: https://developers.openai.com/api/docs/models/gpt-6.3-astra
- Astra system card: https://deploymentsafety.openai.com/gpt-6-3-astra
- DeepSeek API pricing: https://api-docs.deepseek.com/quick_start/pricing
- DeepSeek-V3 report: https://arxiv.org/abs/2412.19437 (671B total, 37B active,
  14.8T tokens, 2.788M H800 GPU-hours full training, abstract fetched)
- DeepSeek-R1 report: https://arxiv.org/abs/2501.12948 (scores below via paper tables)

## Snapshot

| axis | theirs | ours MEASURED today | gap (honest) |
|---|---|---|---|
| 1 Language | DS-V3 MMLU 88.5, GPQA 59.1 VERIFIED; Astra GPQA 96.6% VERIFIED | same-bytes BPB 1.115 (50KB heldout) / 1.366±0.051 (whole stream) on 400M dense2; ARC-Easy 24.0% = chance | no comparable MMLU/GPQA run exists for ours: NOT MEASURED |
| 2 Reasoning | R1 AIME 79.8, MATH-500 97.3 VERIFIED; Astra persistent math 78.5% VERIFIED | 0/100 two-digit, 0/100 three-digit addition (dense2 400M) | unmeasured on MATH/AIME; synthetic arithmetic at chance |
| 3 Long context | Astra 1.05M tokens VERIFIED; DeepSeek API 1M VERIFIED | design target 4M stream (scoped sentence below); needle 0/20 @256k corrected harness | window number larger on paper, retrieval = 0 measured |
| 4 Long video | LVBench 90.6% @ $0.26/answer REPORTED (secondary) | no video eval; vision smoke exact_val 0.0 both arms @2000 steps | no eval exists: NOT MEASURED |
| 5 Agent | Astra Terminal-Bench 4.1 67.3% @ $4.40/task VERIFIED | TB 4.1 official harness 0/21; synthetic fix3 3/3 (N=3) pass@1 | 0% on real TB vs 67.3%; N=3 synthetic not comparable |
| 6 Inference speed | absolute tok/s NOT PUBLIC (Astra "+25% vs 6.2" VERIFIED, no absolute) | decode batch1 241.8 tok/s (dense2 400M, CUDA graph); prefill NOT MEASURED | cannot claim a win: theirs unpublished |
| 7 Cost $/1M | Astra $8 in / $40 out VERIFIED; DS Flash $0.15/$0.60 off-peak VERIFIED | local electricity arithmetic $0.060/1M decode b1 (assumptions below) | ~10x under DS Flash output price, at far lower quality: not a capability win |
| 8 Size/density | frontier export size UNKNOWN (undisclosed in primaries) | 51.8MB @191M formula; density 20.5 (1/BPB)/GB measured point | density is ours to lose; no frontier byte count to beat |
| 9 Train compute | DS-V3 derived 3.29e24 FLOP (6·37B·14.8T, arithmetic from VERIFIED inputs) | current 2.18e18 (6ND @191M,1.9B); C600 projected 4.32e19 | 1.5e6x / 7.6e4x less compute: efficiency claim only, not parity |

## Axis detail

### 1. Language quality (BPB / perplexity / benchmarks)

- DeepSeek-V3: MMLU 88.5, MMLU-Pro 75.9, GPQA 59.1 **VERIFIED** (V3 paper tables,
  https://arxiv.org/abs/2412.19437). DeepSeek-R1: MMLU 90.8 **VERIFIED**
  (https://arxiv.org/abs/2501.12948).
- Astra: GPQA Diamond (no tools) 96.6% **VERIFIED** (system card Table 2,
  https://deploymentsafety.openai.com/gpt-6-3-astra; best observed across
  reasoning efforts incl. Persistent, without production safeguards, per card).
- Ours MEASURED: 400M dense2 same-bytes BPB 1.1152 on 50,000 UTF-8 bytes of our
  heldout vs SmolLM2-135M 0.6781 on the same bytes; whole-stream 1.3664±0.0508
  (`research/BENCHMARKS.md:12-13,30`). Earlier 191M points: tail-median BPB 0.9527
  @1.2B tokens, 0.9432 gate_base @1.9B (`research/SCALING-LADDER.md:18,30`) —
  those use the stream bytes/token denominator; do not compare across rows.
- Incomparability, stated plainly: DeepSeek/Astra publish no BPB on our heldout,
  and we have run no MMLU/GPQA. Cross-corpus BPB is not comparable
  (`research/SCALING-LADDER.md:58-62`). MMLU/GPQA for ours: **NOT MEASURED**.
  Eval we would run: the same-bytes protocol in `research/BENCHMARKS.md:32-43`
  (identical UTF-8 file, both models) plus a standard MMLU-style logprob eval
  once a chat-format checkpoint exists (ARC-Easy logprob harness already exists:
  `research/BENCHMARKS.md:45-47`, result 24.0% vs 25.04% chance, n=200).
- Ours PROJECTED: C600 @12B tokens BPB central 0.698, range 0.566-0.698
  (`research/SCALING-LADDER.md:136-142`) — on our heldout, not DeepSeek's.
- Mechanism that closes it: scale to C600 + BEST-DATA mix
  (`research/SCALING-LADDER.md:156-177`). Decisive test: same-bytes BPB on the
  50KB slice + Wikipedia extract, target ≤0.68 (SmolLM2-135M level).

### 2. Reasoning (MATH/AIME-style)

- R1: AIME 2024 pass@1 79.8, MATH-500 pass@1 97.3, GPQA Diamond 71.5 **VERIFIED**
  (R1 paper, https://arxiv.org/abs/2501.12948). Astra persistent mode: 78.5% on
  open math research problems @24h vs 67.3% max effort **VERIFIED**
  (announcement, https://openai.com/index/introducing-gpt-6-3-astra).
- Ours MEASURED: two-digit addition 0/100, three-digit 0/100 exact match
  (`research/BENCHMARKS.md:15-16,51`); ARC-Easy at chance (above). No MATH/AIME
  eval has been run. Gap on any shared reasoning eval: **NOT MEASURED**.
- Eval plan using existing checkers: `tools/verified/tasks.py` synthetic
  addition (already wired, `research/BENCHMARKS.md:51`) extended to chained
  arithmetic and multi-step word problems with exact-match scoring; a MATH-500
  pass@1 run needs an external set + chat format, not yet run.
- Mechanism: verifiable-task training (RLVR/GRPO) is PENDING test in repo, not
  measured (`research/STACK.md:40` search hit; treated as proposal, not result).

### 3. Long context

- Astra: 1,050,000-token context, max input 922,000, max output 128,000
  **VERIFIED** (https://developers.openai.com/api/docs/models/gpt-6.3-astra).
  DeepSeek API today: 1M context, 384K max output **VERIFIED**
  (https://api-docs.deepseek.com/quick_start/pricing).
- Ours, scoped wording verbatim (`research/NEXT-MODEL-ARCH-v3.md:229-235`):
  *"4M-token stream processing at ~0.48 GB VRAM on the density shape: KDA
  recurrent state (1.12 MiB, fp32) and an exact 8,192-token sliding window stay
  resident with dense HCA latents (45.8 MiB bf16 at 4M), CSA compressed KV and
  indexer keys live fp8 off-GPU (915.5 MiB at 4M), and no exact attention beyond
  the trained 4,096-token RoPE range is claimed until a needle gate passes on a
  compression-trained checkpoint."*
- Ours MEASURED needle (corrected harness; old 6/8 was self-copy, retracted):
  0/40 @32k cross-seam, 0/20 @256k, local control 19/40
  (`research/NIAH-FIX-RESULTS.md:33-36,49-50`). GQA block-sparse gate: 0/4 layers
  pass at ≤10% scan (`research/GQA-SHARP.md:12,170-179`). Plug-in mean-pool HCA
  on current checkpoint fails (relerr 0.69-0.92 vs gate ≤0.05)
  (`research/CONTEXT-CSA-HCA.md:11-21`).
- Gap: 4M stream-processing design vs 1.05M verified window — but retrieval at
  256k is measured 0. CSA/HCA trained-from-scratch is design debt: builder kinds
  do not exist yet (`research/NEXT-MODEL-ARCH-v3.md:251-257`).
- Mechanism: CSA (sharp layer) + HCA (diffuse layers) + KDA gist, trained from
  scratch (`research/NEXT-MODEL-ARCH-v3.md:40-57`). Decisive test: corrected
  NIAH harness (`tools/niah_eval.py` post-fix protocol,
  `research/NIAH-FIX-RESULTS.md:23-27`) on a compression-trained checkpoint.

### 4. Long video

- Astra LVBench: 90.6% @ $0.26/answer (vs 6.2: 89.5% @ $5.11) **REPORTED**
  (VentureBeat, secondary, attributing to OpenAI:
  https://venturebeat.com/technology/openai-launches-gpt-6-3-astra-with-native-audio-video-perception-and-24-hour-persistent-mode).
  The fetched announcement text defines LVBench (hour-long video QA) but does
  not print 90.6/$0.26 in body text — hence REPORTED, not VERIFIED.
- Ours: no video eval exists. Vision learning gate FAILED at smoke budget:
  exact_val 0.0 both arms @2000 steps (`research/NEXT-MODEL-ARCH-v3.md:287,345-354`).
  Encoder design exists (1,989,376 params, 1024 tok/img,
  `research/NEXT-MODEL-ARCH-v3.md:15-16`) but that is not a measurement of QA.
- Eval we would run: synthetic hour-video QA from programmatic rendered
  animations (known event counts/timestamps, e.g. ball-bounce counting in the
  spirit of Astra's tennis demo), exact-match checker with n≥200 questions.
  Cost/answer today: decode-only lower bound, 512 output tokens @241.8 tok/s =
  2.12s → $0.000031 electricity at ASSUMED 0.35kW wall × $0.15/kWh (arithmetic
  §7); prefill cost NOT MEASURED (§6), so a full cost/answer is NOT COMPUTABLE
  until prefill is measured on ~100k-token inputs.

### 5. Agent tasks

- Astra Terminal-Bench 4.1: 67.3% @ $4.40/task; Claude Fable 5.2 65.8% @ $49.98;
  Gemini 4 Neon 61.2% @ $5.82 **VERIFIED** (announcement table,
  https://openai.com/index/introducing-gpt-6-3-astra).
- Ours MEASURED, real TB: 0/21 solved (21 of 66 run; disk limits), official
  Harbor/OpenCode harness, with stated stack handicaps (512-token window,
  ~6 tok/s shared GPU) (`research/TB41-RESULT.md:7-15,43-45`).
- Ours MEASURED, synthetic: fix3 checkpoint 3/3 resolved pass@1 1.0 on
  csv/json/sort, N=3, temp 0, 8 steps (`runs/sft_posttrain_fix3/fix3_at1.json`;
  `research/NEXT-MODEL-ARCH-v2.md:34`). N=3, synthetic families: not comparable
  to TB 4.1.
- Broader set exists: `data-agentic-special` manifest reports
  `"heldout_tasks": 50` with zero identity overlap
  (`data-agentic-special/train.bin.json:27`; also `heldout.bin.json:27`).
  Plan: run the fix3-style episode harness on all 50 heldout identities,
  report pass@1 (not yet run as a headline result).
- Mechanism: full-body SFT (`trainable="all"`) fixed format learning where the
  frozen slice could not (`research/NEXT-MODEL-ARCH-v2.md:34`).

### 6. Inference speed

- DeepSeek/Astra absolute decode/prefill tok/s: **NOT PUBLIC** in fetched
  primaries. Astra claims +25% serving speed vs 6.2 (standard and fast modes)
  **VERIFIED** (announcement) — relative only. DeepSeek pricing page publishes
  no tok/s (https://api-docs.deepseek.com/quick_start/pricing).
- Ours MEASURED inference: decode batch1 241.8 tok/s (4.14ms/token, CUDA graph,
  dense2 400M ckpt), batch16 106.3 tok/s/seq, 1,701 tok/s aggregate
  (`research/BENCHMARKS.md:17-18,55`). Prefill tok/s: **NOT MEASURED**
  (128-token prefill in that harness, no prefill rate reported,
  `research/BENCHMARKS.md:55`; v3 design: "no prefill wall-clock is claimed",
  `research/NEXT-MODEL-ARCH-v3.md:88`).
- Ours MEASURED training (do not mix with inference): median 25,343.9 tok/s,
  train138m journal (`research/SCALING-LADDER.md:13`; `research/SPEED-100K.md:18-20`).
  Projected clean training stack ~29,300 tok/s (`research/SPEED-100K.md:193`,
  PROJECTED) — training only. 100k tok/s training: not reachable as configured
  (`research/SPEED-100K.md:36-37`).
- Older note superseded: `research/INFERENCE-EFFICIENCY.md:61-71` (2026-12-07)
  lists decode tok/s as unmeasured; `research/BENCHMARKS.md` (2026-12-09) later
  measures it. Prefill remains unmeasured at read time.

### 7. Cost

- Astra API: $8 input / $0.40 cached / $40 output per 1M tokens **VERIFIED**
  (announcement pricing section + API model page); above 272k input tokens:
  $16 / $0.80 / $60 **VERIFIED** (API model page).
- DeepSeek API (current, off-peak): Flash $0.15 cache-miss input / $0.60 output,
  cache-hit $0.003; V4-Pro $0.66 / $1.98; peak hours double **VERIFIED**
  (https://api-docs.deepseek.com/quick_start/pricing). This is the current API,
  not V3-era pricing.
- Ours local electricity (ASSUMED inputs, stated: 0.35kW wall draw × $0.15/kWh;
  TDP/wall power is not metered in repo, so this is arithmetic, not a meter
  reading): decode b1 @241.8 tok/s → $0.060/1M output tokens; batch16 aggregate
  @1,701 tok/s → $0.0086/1M. Arithmetic: 0.35×0.15/(tok/s×3600)×1e6.
  Comparison honesty: ~10x below DeepSeek Flash output price and ~660x below
  Astra output price per token, at incomparably lower quality (§1-2). Token
  price without quality parity is not a capability win.
- Rental: MTS slices 30 BYN/day per 4GB slice — **REPORTED-BY-OWNER** (task
  brief; no repo file found, grep over `research/` = 0 hits). No FX conversion
  done; no $/1M figure derived from it.
- Training electricity at 25,344 tok/s would be ~$0.00058/1M training tokens
  (same ASSUMED inputs) — listed only to prevent mixing: training throughput
  is not serving cost.

### 8. Size / density

- Frontier export size: **UNKNOWN**. Astra/DeepSeek primaries fetched disclose
  no export file size for Astra; DeepSeek-V3 total/active params are published
  (671B/37B, §9) but no export MB is quoted here. Do not invent one.
- Ours PROJECTED arithmetic (2.1667 bits/param formula,
  `research/SCALING-LADDER.md:95-99`): 191M → 51.8MB; A12 200.7M → 54.4MB;
  C600 600M → 162.5MB (`research/NEXT-MODEL-ARCH-v3.md:162-165`).
  (Brief's "~54.2MB @~200M" vs repo 54.4MB @200.70M: repo wins.)
- Density proxy (1/BPB per export GB): MEASURED point 20.5 at 191M
  (BPB 0.9432, 51.8MB; arithmetic from `research/SCALING-LADDER.md:18,103`);
  PROJECTED central falls with scale: 22.2 → 13.7 → 8.8 at 191M/350M/600M
  Chinchilla (`research/SCALING-LADDER.md:136-142,188-193`).
- Small-file claims from older/smaller checkpoints exist
  (`research/INFERENCE-EFFICIENCY.md:24,54`: 7.4MB ternary file) — different
  checkpoint, do not substitute for the 191M/200M rows above.

### 9. Training compute

- DeepSeek-V3: 671B total, 37B active/token, 14.8T tokens, 2.788M H800 GPU-hours
  full training (2.664M pretraining per paper breakdown) **VERIFIED**
  (https://arxiv.org/abs/2412.19437). Paper does not state total FLOPs;
  derived 6·37e9·14.8e12 = **3.29e24 FLOP** (arithmetic, MoE active-param
  convention; labelled derived, not paper-stated).
- Ours: current anchor 6ND = 2.18e18 @191M×1.9B tokens (arithmetic on
  `research/SCALING-LADDER.md:17-18` inputs); ladder Chinchilla C=120N²:
  191M 4.39e18, 600M 4.32e19, 1.3B 2.03e20 (`research/SCALING-LADDER.md:50-56`).
- Ratios (arithmetic): DS-V3 derived / C600 projected = 76,056x; / current
  1.9B-token run = 1.51e6x. Streaming-pool caveat: ratios compare FLOPs, not
  quality per FLOP.
- Mechanism claim allowed: "same BPB-class result for ~1e5-1e6x fewer FLOPs"
  only once §1's decisive test passes at C600. Until then: compute gap only.

## Breakthrough gates (WIN = all numbers on the same run, measured)

Each gate is a claim license. Missing any number = no claim.

| axis | WIN gate (concrete) | justification |
|---|---|---|
| 1 Language | same-bytes BPB ≤0.68 on the BENCHMARKS 50KB slice AND ≤0.75 on Wikipedia extract, export ≤200MB | matches/beats SmolLM2-135M 0.678/0.727 same-bytes (`research/BENCHMARKS.md:12-13`) at small scale |
| 2 Reasoning (narrow) | ≥50% exact on 3-digit addition, n≥500, AND ≥30% on depth-6 chained arithmetic, exact-match checker | R1 MATH 97.3 is not the gate; verifiable synthetic arithmetic is the closable slice |
| 3 Long context | needle ≥18/20 @256k AND ≥16/20 @1M on corrected harness, ≤2GB VRAM resident for state+window+dense latents | 90%/80% exact retrieval vs measured 0/20; context count alone never a win |
| 4 Long video | ≥85% synthetic hour-QA (n≥200) at ≤$0.05/answer metered local cost | Astra REPORTED 90.6% @ $0.26: gate = accuracy −5.6pts for cost ×0.19 |
| 5 Agent | ≥40% pass@1 (≥20/50) on data-agentic-special heldout identities, ≤$0.10/task metered | TB frontier 67.3% is real-world; 40% on synthetic heldout is the closable slice |
| 6 Inference | decode b1 ≥500 tok/s at ≤4GB AND prefill tok/s measured @100k tokens, ΔBPB ≤0.01 vs pre-change ckpt | 2.07x our measured 241.8; theirs NOT PUBLIC so gate is internal, not "beat Astra" |
| 7 Cost | wall-metered (not assumed TDP) ≤$0.20/1M output tokens served at batch≥8, quality = gate-1 ckpt | undercuts DS Flash $0.60 output VERIFIED by 3x at stated quality |
| 8 Size | BPB ≤0.85 same-bytes MEASURED on the exported artifact at ≤60MB export | density ≥19.6/GB sustained after export tax, not training-ckpt BPB |
| 9 Compute | BPB ≤0.70 same-bytes at total C ≤1e20 FLOP | ~3e4x less than DS-V3 derived 3.29e24 for a small-model quality point |

**IMPOSSIBLE at our scale (plainly):** absolute benchmark breadth — MMLU 88.5-90.8,
GPQA 59.1-96.6, R1 MATH-500 97.3/AIME 79.8, Astra persistent-mode long-horizon
work. Winning there needs frontier knowledge/reasoning breadth (§1-2, §9 ratios).
Real-world LVBench parity (§4) is also not claimable until a video-trained
checkpoint exists; the synthetic-QA gate above is a niche claim, not parity.
Scoreboard honesty is the deliverable: a breakthrough claim without its gate
row passing is marketing.

## Top-3 breakthrough bets

Ranked by (gap closable with our mechanisms) × (measurability with existing
harnesses).

1. **Synthetic agent pass@1 on 50 heldout identities.** Mechanism MEASURED for
   format learning (fix3 3/3, `runs/sft_posttrain_fix3/fix3_at1.json`); set and
   zero-overlap manifest exist (`data-agentic-special/train.bin.json:27`).
   Single proving experiment: run the fix3 episode harness (temp 0, 8 steps)
   on all 50 heldout tasks; WIN = ≥20/50 pass@1 (§5 gate). Closes the widest
   measurable gap (TB 0/21 → a real heldout number) with zero new builder work.
2. **CSA/HCA trained-from-scratch needle retrieval.** Mechanism: split-layer
   CSA/HCA + KDA gist (`research/NEXT-MODEL-ARCH-v3.md:40-57`); plug-in version
   MEASURED FAIL, so only trained-from-scratch counts
   (`research/CONTEXT-CSA-HCA.md:11-21`). Single proving experiment: implement
   csa/hca builder kinds (file list `research/NEXT-MODEL-ARCH-v3.md:259-278`),
   indexer-KL warm-up, short compression-in-loop run, then corrected NIAH
   @32k/256k; WIN = §3 gate. Highest ceiling (4M stream), highest debt.
3. **TTT-Linear fixed-state plateau fix.** Mechanism targets the measured
   weakness that fixed-state layers plateau after ~16k tokens (literature:
   Sun et al. arXiv:2407.04620, cited `research/FRONTIER-IDEAS.md:184-192`).
   Repo-named cheapest decisive test: 30M hybrid, replace one KDA layer with
   TTT-Linear, ≤1 GPU-hour (`research/FRONTIER-IDEAS.md:200`). WIN = loss keeps
   improving 16k→32k where KDA plateaus, same params. Cheapest to falsify.
   (Elastic-loop proto exists but ran undertrained/seed-0 regime-probe only,
   `research/ELASTIC-LOOP.md:51-60` — not a ranked bet until a full run.)
   RentGPU/MTS slices (§7, REPORTED-BY-OWNER) scale wall-clock for bets 1-2;
   they are procurement, not a capability mechanism.

## Unverified / not-public list

- LVBench 90.6% @ $0.26/answer: REPORTED (secondary), not in fetched
  announcement body text. URL in §4.
- Astra absolute decode/prefill tok/s: NOT PUBLIC (only "+25%" relative).
- DeepSeek absolute API tok/s: NOT PUBLIC in fetched pricing page.
- Frontier export MB (Astra, DeepSeek API models): UNKNOWN, undisclosed.
- DeepSeek-V3 total training FLOPs: DERIVED 3.29e24 (6ND arithmetic), not
  paper-stated; paper states GPU-hours/params/tokens.
- Ours MMLU/GPQA/MATH/AIME, prefill tok/s, video QA, 50-task pass@1:
  NOT MEASURED today (gaps named in §1,2,4,5,6).
- MTS 30 BYN/day/4GB: REPORTED-BY-OWNER, no repo file.
- Local-electricity $/1M figures: arithmetic on ASSUMED 0.35kW × $0.15/kWh,
  not metered. Gate §7 requires metering.

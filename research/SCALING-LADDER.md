# Scaling ladder: 191M to 1.3B at Chinchilla tokens

**Date:** 2026-12-12. Docs/arithmetic only. CPU, no training, no downloads.
All anchor numbers recomputed from journals and checkpoint files this session;
where the brief's anchors disagree with the journals, the journal wins and the
discrepancy is stated.

## 1. Anchor verification (recomputed, not trusted)

| anchor | brief | recomputed (this session) | verdict |
|---|---|---|---|
| Params N0 | 191,351,292 | `configs/train138m.toml` header: measured by `DormouseModel(...).parameters()`, 12 blocks × two SwiGLU FFNs (`moe_shared`+`moe_experts`), factored table rank 128 | accepted |
| Median tok/s, steps >1000 | ~25,344 | **25,343.9** (n=145,486 step rows, `runs/train138m/run.jsonl`) | exact match |
| Effective TFLOP/s | ~27 | **29.10 TFLOP/s** at median (6·N·25,343.9); 27.77 at mean tok/s (24,186.9); 28.22 trimmed mean. Whole-run sustained incl. evals/pauses: 23,185 tok/s (1.200B tokens / 14.38 h span) | brief's 27 is the mean-based rate; median-based 29.10 used below, footnote in §7 |
| Training ckpt bytes/param | ~4.01 B/param | `runs/train138m/ckpt.pt` = 1,150,467,621 B = **6.012 B/param**; `runs/cont_v1_init.pt` = 765,651,359 B = **4.001 B/param** | brief's 4.01 matches the stripped init file, not the live training ckpt (difference = bf16 EMA shadow, +2 B/param, `train/ema.py`: average lives on the parameter device) |
| Export bits | 2.17 bits/param | (11×2 + 1×4)/12 = 2.1667 bits/param → MB = N×2.1667/8/1e6 (brief formula, applied to total N) | used as specified; approximation, see §4 |
| Tokens seen, train138m | 1.9B (brief) | Journal starts at step 0 with planned `tokens=2,300,000,000`, 280,761 steps; last step row is 146,486 × 8,192 tok = **1.200B tokens** (52% of plan); `ckpt.step` = 146000 | **brief conflation corrected below** |
| BPB at anchor | 0.94 @1.9B | train138m evals (every 200 steps): last-20 median **0.9527**, last eval 0.9657, min 0.9385 @ step 141,599, all at 1.2B tokens. The 1.9B figure is 1.2B base + 0.7B `cont_v1` continuation (`configs/cont_v1.toml` header); BPB 0.9432 there is the r2 `gate_base` loss 2.376953 nats (below) | two points, same N, different D — see §5 |

Provenance of the "r2 BPB 0.9236" figure (found, verified):

- `runs/sft_posttrain_full_r2/run.jsonl`, `kind=gate`, step 3500: base-heldout
  loss **2.327637 nats**. BPB = loss / (bytes_per_token × ln 2) with
  bytes_per_token = 3.63578 (`configs/train138m.toml`; the identity checks
  exactly against train138m eval pairs, e.g. loss 2.428711 / BPB 0.963724 =
  2.5203 = 3.63578 × ln 2). 2.327637 / 2.5203 = **0.9236 BPB**. ✓
- But this is **post-SFT** (3,500 steps × 4,096 tok ≈ 14.3M SFT tokens, 25%
  pretrain replay, init `runs/cont_v1_init.pt` = the 1.9B-token base). The
  clean pre-SFT reading is the same run's `gate_base` row (step 0): loss
  2.376953 → **0.9432 BPB at 1.9B tokens**. `sft_posttrain_plain_r2` gate@3500
  gives 2.358398 → 0.9358 BPB, same init.
- `cont_v2` final is degenerate (live weights 47.70 BPB per
  `research/NEXT-MODEL-GATES.md`) and is excluded, as instructed. Its journal
  BPB must not be quoted.
- `runs/cont_v1/` itself is absent from this repo (only
  `cont_v1_stopped429`, SIGTERM at step 429, no evals); the 1.9B provenance
  rests on the cont_v1 config header plus the r2 gate rows on its init file.

Recorded peak training memory: `peak_gib = 3.045` on every train138m eval
(8,192 tok/step: batch 1 × pack_docs 4 × seq 2048, grad_checkpoint on,
cuda_graph on, bf16 activation store).

## 2. Compute ladder at Chinchilla tokens D = 20·N

Assumptions held constant across sizes (per brief): effective rate
29.10 TFLOP/s (median-based, total-N accounting); loop multipliers apply to
the looped fraction only — mean passes 2.5 on half the layers = ×1.75 time,
mean 2.0 on half = ×1.50 time. tok/s = TFLOP/s / (6N). C = 6ND = 120·N².

| N | D=20N | C=6ND (FLOP) | tok/s | hours bare | hours ×1.50 | hours ×1.75 | days bare / ×1.75 | vs SmolLM2-135M C≈1.62e21 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 191M (current) | 3.83B | 4.39e18 | 25,344 | 41.9 | 62.9 | 73.4 | 1.7 / 3.1 | 369× less |
| 350M | 7.00B | 1.47e19 | 13,856 | 140.3 | 210.5 | 245.6 | 5.8 / 10.2 | 110× less |
| 600M | 12.00B | 4.32e19 | 8,083 | 412.4 | 618.6 | 721.7 | 17.2 / 30.1 | 37.5× less |
| 1.0B | 20.00B | 1.20e20 | 4,850 | 1,145.6 | 1,718.4 | 2,004.8 | 47.7 / 83.5 | 13.5× less |
| 1.3B | 26.00B | 2.03e20 | 3,730 | 1,936.0 | 2,904.0 | 3,388.0 | 80.7 / 141.2 | 8.0× less |

Plain statement on SmolLM2-135M (BPB 0.678, 2T tokens): **every ladder size
still loses on compute, by 8× (1.3B) to 369× (191M).** Even the largest rung
at full Chinchilla tokens spends 8× fewer FLOPs than SmolLM2-135M spent
overtraining a smaller model. Cross-corpus BPB is not directly comparable
(different heldout, tokenizer, bytes/token); the compute ratio is.

Caveat on the constant-TFLOP/s assumption: larger GEMMs usually run at higher
efficiency, but activation-checkpoint recompute, memory traffic and the
fixed 8,192 tok/step geometry push the other way. Treat hours as the
brief-specified extrapolation, ±10% (see §7), not a measurement.

## 3. Training VRAM (vs 16 GB card = 14.9 GiB usable)

Static per brief: weights bf16 2 B + grads 2 B + Adam-8bit m/v 2 B = 6 B/param.
As configured in `train138m.toml` there is a fourth term the brief omits:
the bf16 EMA shadow (`shadow_dtype="bf16"`, `weight_average=0.995`, lives on
GPU) = +2 B/param → 8 B/param. Activations: gradient checkpointing on,
8,192 tok/step held fixed; measured non-static overhead at 191M is
3.045 GiB peak − 1.426 GiB static(8) = **1.62 GiB** (CUDA context, graph
buffers, workspace, checkpointed layer inputs, one-layer recompute transient).
Held at 1.62 GiB across the ladder (assumption; checkpointed inputs grow with
layers×d_model but stay ≪1 GiB at these widths; sensitivity in §7 holds even
at ×2 overhead).

| N | static 6 B/param (GiB) | static 8 B/param incl. EMA (GiB) | +1.62 GiB overhead, as-configured (GiB) | verdict vs 14.9 GiB |
|---|---:|---:|---:|---|
| 191M | 1.07 | 1.43 | 3.05 (= measured peak ✓) | fits, 11.8 GiB margin |
| 350M | 1.96 | 2.61 | 4.23 | fits |
| 600M | 3.35 | 4.47 | 6.09 | fits |
| 1.0B | 5.59 | 7.45 | 9.07 | fits |
| 1.3B | 7.26 | 9.69 | 11.31 | fits, 3.6 GiB margin |

VRAM ceiling (extrapolated, same assumptions): memory binds at ≈1.78B params
with EMA (8 B/param), ≈2.37B without. Checkpoint disk is separate:
live training ckpt ≈6.01 B/param on disk (measured, §1) → 1.3B ≈ 7.8 GB per
checkpoint file.

## 4. Export and inference size

Export MB = N × 2.1667 / 8 / 1e6 (brief formula; treats every block alike and
applies ternary bits to the factored embedding/head too, so read it as a
relative-density accounting, not a byte-exact file prediction):

| N | export MB | inference weights bf16 (GiB) | + KV window 16 MiB + KDA state | inference total, batch 1 |
|---|---:|---:|---:|---:|
| 191M | 51.8 | 0.36 | 16 MiB + 1.5 MiB (measured geometry: 8 KDA layers × 12 heads × 64×64 fp32) | ≈0.38 GiB |
| 350M | 94.8 | 0.65 | same structure, ≪0.1 GiB | ≈0.75 GiB |
| 600M | 162.5 | 1.12 | same | ≈1.22 GiB |
| 1.0B | 270.8 | 1.86 | same | ≈1.96 GiB |
| 1.3B | 352.1 | 2.42 | same | ≈2.52 GiB |

Weights dominate inference at every rung; KV window (16 MiB, 8,192-token ring)
and KDA recurrent state (~1.5 MiB at current geometry, scales with
heads×layers×head_dim²) are rounding terms. Nothing in inference breaks.

## 5. Expected quality: underdetermined fit, literature-anchored projection

**Our own Chinchilla fit is underdetermined. Do not fit one.** L(N,D) =
E + A·N^−α + B·D^−β has five parameters. We have two usable points at the
*same* N (191M @ 1.2B tokens, BPB ≈0.953 tail-median; 191M @ 1.9B,
BPB 0.9432 gate_base), one of them reached via a continuation schedule, and
the 0.9236 point is post-SFT. Nothing here identifies α separately from the
level. Any α fitted to this would be invented.

What is defensible: anchor the literature shape (Hoffmann et al. Approach 3:
α=0.34, β=0.28, A=406.4, B=410.7, E=1.69, loss in nats) to our measured point
and extrapolate relatively:

L(N,20N) = L₀ + A·(N^−α − N₀^−α) + B·((20N)^−β − D₀^−β), with N₀=191M,
D₀=3.83B, L₀ = 2.1925 nats (BPB 0.870) derived from the 1.9B gate_base point
moved to Chinchilla D by the literature D-term. BPB = nats / (3.63578·ln2).

**EXTRAPOLATION — ranges only, no promises.** Sensitivity over α ∈ [0.28, 0.34]
with A held fixed (A was fitted jointly with α=0.34 in the literature, so the
α=0.28 end is an optimistic-gain bound, not a refit; range width is method
uncertainty). Anchoring instead on the 1.2B tail point shifts every value
down by ≈0.05 BPB.

| N @ D=20N | BPB central (α=0.34) | BPB range (α 0.28–0.34) | density (1/BPB) per export GB, central |
|---|---:|---:|---:|
| 191M @ 3.83B | 0.870 (derived, not measured) | — | 22.2 |
| 350M @ 7.0B | 0.772 | 0.697–0.772 | 13.7 |
| 600M @ 12.0B | 0.698 | 0.566–0.698 | 8.8 |
| 1.0B @ 20.0B | 0.639 | 0.458–0.639 | 5.8 |
| 1.3B @ 26.0B | 0.612 | 0.408–0.612 | 4.6 |

Honest caveats, all load-bearing: (1) the additive-offset anchor assumes our
corpus/tokenizer offset vs the literature corpus stays constant in nats
across scale — unverifiable from two same-N points; (2) ternary quantization
tax at <600M is cited at +0.23–0.33 nats even at 100–300B tokens
(`research/BEST-DATA.md` §2, from `research/TERNARY-COST.md`), and parity
only at ≥1.3B params / 100B tokens — the anchor absorbs the tax only at
191M and only if it is scale-constant in nats; (3) bytes/token will differ
for the BEST-DATA mix, moving BPB at fixed nats. The α=0.34 column is the
least-bad central case; even it projects 600M at 0.698, i.e. merely level
with SmolLM2-135M's 0.678 headline on a *different* eval — no quality crown
is claimed at any rung.

## 6. Data supply (BEST-DATA mix, shares scaled)

BEST-DATA (`research/BEST-DATA.md` §4) designed its 3.83B-token mix at
1 epoch: owned unique 1,680M (hard15-v1 rows on /mnt) + streamed 1,764M
(FineWeb-Edu 1,100M, DCLM-baseline 463M, StarCoderData 200M) + chat/agent.
Shares: web+math 72%, code 18%, chat 6%, agent 4% (agent seen capped at
4× effective-unique pool; shorts fall to web). Scaling those shares:

| N, D needed | web+math 72% | code 18% | chat 6% | agent 4% seen | feasibility |
|---|---:|---:|---:|---:|---|
| 191M, 3.83B | 2.75B | 0.69B | 0.23B | 0.15B | as planned in BEST-DATA |
| 350M, 7.0B | 5.04B | 1.26B | 0.42B | 0.28B | web/code stream pools ≫ need (FineWeb-Edu ≥1.3T, StarCoderData ~250B tok); chat pool est. 450–530M tok just fits 1 epoch; agent needs ≥70M effective-unique at ≤4 epochs vs the 38.3M gate at 191M place — gate cuts agent to ≈153M seen, rest to web, unless generators expand ~1.8× |
| 600M, 12.0B | 8.64B | 2.16B | 0.72B | 0.48B | chat exceeds Smol-SmolTalk pool (~0.5B): cap chat, move ~0.22B to web; agent needs 120M effective-unique: gate-cut most to web; code needs 1.67B streamed top-up over owned 489M (pool fine, gated-auto terms are the gate) |
| 1.0B, 20.0B | 14.4B | 3.6B | 1.2B | 0.8B | chat/agent shares impossible at 1 epoch / ≤4 epochs with current pools; ~1.5B+ reallocated to web/code streams (pools fine). Token bin 40 GB → /mnt only (/home had 28 GB free, BEST-DATA §1) |
| 1.3B, 26.0B | 18.7B | 4.7B | 1.6B | 1.0B | same reallocations, larger; bin 52 GB on /mnt |

Raw unique-token supply for web+code is **not** the constraint at any rung
(streamable pools are 50–300× the need). The binding data constraints are
the small pools: chat (~0.5B) and agent effective-unique generation
(measured keep rates 3–19% of submitted tokens, BEST-DATA §3.4). Encode wall
at the measured 152k tok/s single-stream: 7.0h @3.83B → 47.5h @26B;
sharded over 20 cores ≈ ÷20 (estimate, BEST-DATA §5).

## 7. Recommendation: 600M for the next pretrain

**Target: 600M params, D = 12.0B tokens, with or without loops.**

- Wall: 17.2 days bare, 30.1 days at loops ×1.75 — the largest rung whose
  wall stays in weeks even if mean-passes-2.5 loops are adopted. (At the
  brief's mean-based 27 TFLOP/s, or sustained-rate accounting, add ≈5–9%.)
- VRAM: 6.09 GiB as-configured (est.) of 14.9 GiB — fits with 2.4× margin;
  no recipe change forced by memory.
- Quality/density: central BPB 0.698 (range 0.566–0.698) vs 0.772 at 350M
  and 0.870 derived at 191M-Chinchilla. Density (1/BPB per export GB) falls
  22.2 → 13.7 → 8.8 across 191M/350M/600M: each step costs ~35% density.
  600M is where absolute quality gain per step is still material (−0.074
  BPB vs 350M central) before the curve flattens (−0.059 to 1B, −0.027 to
  1.3B) while export size and wall keep compounding ∝N and ∝N².
- Data: 12B unique is buildable by streaming (web+code pools over-provisioned
  50×); the chat/agent shares must be capped and reallocated to web under
  BEST-DATA's own pre-registered rules — a documented mix change, not a
  repetition compromise. Never backfill with a second epoch.
- Fallback if density outranks absolute quality: 350M (10.2 days at ×1.75,
  chunk of the density curve retained), accepting ≈0.07 BPB central worse.

**What breaks first above 600M** — in order: (1) *mix feasibility*, already
at 600M for literal shares (chat pool, agent gate), worsening ∝N; (2) *wall
and failure exposure* ∝N² (1B loops = 83.5 days in one run; a restart at
day 60 discards more than the whole 350M run); (3) *density* — export MB
grows ∝N for ∝N^−α BPB returns. VRAM does **not** break first: it binds only
at ≈1.78B params as-configured (extrapolated ceiling, §3), above the entire
ladder. Raw web/code token supply never binds in this range.

## 8. Assumptions and reproducibility

- Rate: median tok/s over steps >1000 from `runs/train138m/run.jsonl`
  (25,343.9; n=145,486). Using the brief's 27 TFLOP/s (mean-based) inflates
  all hours by 7.8%; whole-run sustained rate (23,185 tok/s incl. evals)
  inflates by 9.3%. Hours are steady-state training time, excluding build.
- Recompute: parse `run.jsonl` step rows (`tok_s`, `step`), eval rows
  (`bpb`, `loss`), gate rows (`kind=gate`/`gate_base`); BPB↔nats via
  bytes_per_token 3.63578. Checkpoint sizes from `ls`/`zipfile` on
  `runs/train138m/ckpt.pt` and `runs/cont_v1_init.pt`.
- Loop multipliers ×1.5/×1.75 taken as given in the brief (extra passes on
  half the layers); inference cost of loops is not costed here.
- VRAM overhead held at the measured 1.62 GiB residual; at ×2 overhead the
  1.3B as-configured estimate is 12.93 GiB — verdict unchanged.
- Literature constants: Hoffmann et al. Approach-3 fit (α=0.34, β=0.28,
  A=406.4, B=410.7, E=1.69). SmolLM2-135M figures (0.678 BPB, 2T tokens,
  C≈1.62e21) as given in the brief, not re-measured.
- No commit made (per task). Files read: journals above, `configs/train138m`,
  `configs/cont_v1`, `research/BEST-DATA.md`, `research/NEXT-MODEL-GATES.md`,
  `research/INFINITE-CONTEXT.md` (§5.1 KV/KDA sizes), `src/.../train/ema.py`.

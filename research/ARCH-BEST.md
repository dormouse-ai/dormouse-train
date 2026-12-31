# Best overall architecture at sufficient scale (ARCH-BEST)

Date: 2026-12-12. Design document only. No code, no training, no commit.
Question: assuming data and compute are sufficient, what is the best overall
architecture for this stack? Scale is not the constraint here; architecture
choice is. Where scale *was* the constraint in prior docs (the 600M
recommendation under our wall/VRAM limits, `SCALING-LADDER.md:181-199`), this
doc says so and does not inherit the constraint.

Labels on every load-bearing number: **MEASURED** (repo file:line),
**DECISION** (judgment made here), **ESTIMATE** (arithmetic from stated
inputs, shown). Literature numbers are labelled with their source in
`FRONTIER-IDEAS.md`.

## 0. Frontier anchor: GPT-6.3 Astra (PRIMARY)

Fetched this session from the primary announcement,
https://openai.com/index/introducing-gpt-6-3-astra (webfetch, 2026-12-12).
Facts used below, all from that page:

- Native audio as tokens and joint video-frame encoding ("process sound
  directly as tokens"; "encode video frames together, a form of compression
  that uses fewer tokens than processing each frame individually"), with
  selective revisit of a few seconds of an hour-long video at higher frame
  rate. No token rates, context length, or parameter counts are disclosed
  on the page. **PRIMARY (absence is also a fact: no rate/context claim
  about Astra is licensed by this source).**
- Persistent mode: work on one request for hours, sometimes more than a
  day; 78.5% vs 67.3% (max effort) on internal 24h-budget math problems.
- Benchmarks/cost-per-task (their table): Terminal-Bench 4.1 67.3% at
  $4.40/task; AA Intelligence Index v5.0.2 64.0; Vals Index 71.7% at $15.94;
  FrontierCode-AA 48.4%.
- API pricing unchanged from 6.2: $8 / $0.40 cached / $40 per 1M tokens
  (input / cached input / output).

Design consequence: Astra-like frontier dense is the reference for
*capability at their scale*. This doc does not claim to beat those absolute
benchmarks by architecture (see §10). It claims axes where the combination
below is structurally different: scoped long-stream bytes, export density,
active-FLOP cost, persistence mechanics.

## 1. Size columns (DECISION shapes, arithmetic shown)

Three columns everywhere: **200M density** (measured shape), **7B-class
dense-equivalent** (reference), **35B-total / ~3B-active sparse** (headline
sufficient-scale shape).

Backbone formulas used for ESTIMATE columns (from the measured builder
accounting): attention/block (GQA-proxy shapes, 2 kv heads, head_dim 64)
`= 2d² + 256d`; SwiGLU FFN `= 3·d·d_ffn`;
`NEXT-MODEL-ARCH-v3.md:99-107`. Factored embed (rank 128, vocab 65536)
`= 128·(65536+d)` (`NEXT-MODEL-ARCH-v3.md:108-110`). CSA allowance/layer
`= 1160d + 1024`, HCA allowance/layer `= 128d + 16384`
(`NEXT-MODEL-ARCH-v3.md:124-125` instantiated: 891,904 and 114,688 at d=768).

| | 200M density (A12) | 7B-class dense-equiv | 35B sparse (headline) |
|---|---|---|---|
| Layers (period-4 tiles) | 12 ×4 (MEASURED) | 52 ×4 = 13 periods | 32 ×4 = 8 periods |
| Pattern counts K/C/H | 6 / 3 / 3 (MEASURED, `NEXT-MODEL-ARCH-v3.md:27-28`) | 26 / 13 / 13 | 16 / 8 / 8 |
| d_model / heads×64 / kv heads | 768 / 12×64 / 2 (MEASURED) | 3072 / 48×64 / 2 | 2048 / 32×64 / 2 |
| FFN form | widened dense, single SwiGLU (DECISION per v3.1 D1, `NEXT-MODEL-ARCH-v3.md:304-310`) | dense SwiGLU d_ffn=12288 (4.0×d) | 1 shared expert d_ffn=4096 + 160 routed experts d_ffn=1024, top-8 (§2) |
| Param arithmetic | meta-build total 200,702,047 (`NEXT-MODEL-ARCH-v3.md:132`), JEPA line removed v3.1 → **200,595,294** (`:330-334`) | blocks: (19,660,800 attn + 113,246,208 FFN) ×52 = 6,911,164,416; + CSA/HCA allowances 51,663,872; + factored embed 8,781,824 = **6,971,610,112** | core: (8,912,896 attn + 25,165,824 shared) ×32 + factored embed 8,650,752 = 1,099,169,792; routed: 160 experts × 6,291,456 × 32 = 32,212,254,720; + CSA/HCA allowances 21,248,000 → total **33,332,666,368** |
| **TOTAL params** | **200,595,294 (MEASURED)** | **≈6.97B** (backbone arithmetic; +<1% subsystem allowance §3/§6, ESTIMATE) | **≈33.3B** (+<0.2% routers/encoders/tape allowance, ESTIMATE) |
| **ACTIVE params/token** | 200,595,294 (dense) | 6,971,610,112 (dense) | core 1,099,169,792 + top-8 routed/layer (8×6,291,456×32=1,610,612,736) + allowances 21,248,000 = **2,731,024,384** |
| Train tokens D (DECISION) | 4.01B = 20N (`NEXT-MODEL-ARCH-v3.md:162-165`, MEASURED formula) | 140B ≈ 20N | 210B = 77 tok/active-param (DECISION: MoE experts need more tokens than Chinchilla-on-active; well under 20×total=667B) |
| Train FLOPs C=6·N_active·D (ESTIMATE, `SCALING-LADDER.md:48` formula) | 4.83e18 | 5.86e21 | 3.44e21 |

Why these sizes: 200M is the measured density shape (its BPB-per-export-byte
was the ladder's best density rung, `SCALING-LADDER.md:188-193`). The 7B
column is a dense-equivalent reference so every "beats dense" claim has a
denominator. The headline column keeps active compute at the 3B class
(the brief's ~35B/~3B) while total capacity reaches 33B. Note what
sufficient scale does *not* change: at our measured local wall the 600M
rung was still the recommendation (`SCALING-LADDER.md:181-185`); the 33B
column is only defensible under this doc's sufficient-compute premise, and
`SPARSE-35B.md:13-17` measured that monolithic 35B training on one 16GB
card is infeasible (staged ≈10-11 months for 20B tokens). That constraint
is parked by premise, not refuted.

## 2. Backbone

### 2.1 Layer pattern (DECISION, scaled from measured v3)

Repeating period-4 cycle **[kda, kda, csa, hca]** tiled over depth:
KDA 50% / CSA 25% / HCA 25% at every size. Measured basis: v3 chose this
cycle because diffuse layers cannot be served by selection (→ HCA dense
over all latents) while sharp layers need a learned spike scorer (→ CSA
indexer), `NEXT-MODEL-ARCH-v3.md:40-51`; KDA layers process every token
with no selection, so the gist of the full stream is always carried
(`:30-38`). CSA/HCA parameters carry over: CSA m=4, top-k=512 entries,
H_I=8×64 indexer; HCA m′=128 dense; exact SWA window 8192 at inference,
4096 training window (`:59-66`).

| Layer role | Fraction | Why |
|---|---|---|
| KDA (recurrent) | 1/2 | O(1) state, every token updates+reads; the stream-carrying substrate |
| CSA (compressed sparse attn) | 1/4 | Learned indexer selects 512 compressed entries (≈2048 source tokens) + SWA exact; sharp-retrieval role |
| HCA (compressed dense attn) | 1/4 | Dense over all m′=128 latents; diffuse-reading role, no selection error |

Honesty carried from v3: plug-in (zero-shot) compression on the current
checkpoint FAILS its gate 4/4 layers (`NEXT-MODEL-ARCH-v2` amendment record
in `NEXT-MODEL-ARCH-v3.md:54-57`); this design trains CSA/HCA from scratch
with compressor + indexer-KL warm-up. CSA/HCA kinds do not exist in the
train builder today (P2 debt, `NEXT-MODEL-ARCH-v3.md:251-278`) — a build
gate, not a quality claim.

### 2.2 FFN / MoE (DECISION at 33B; dense at 200M)

- **200M column: widened dense, no MoE.** MEASURED: widened-dense B beats
  MoE A by 0.4975 BPB@800 and A's router grad is exactly 0
  (`NEXT-MODEL-ARCH-v3.md:306-310`). At this scale MoE is a measured loss.
- **33B column: shared + fine-grained routed experts.**
  1 always-on shared expert (d_ffn=4096, isolates common knowledge) +
  160 routed experts (d_ffn=1024 each, fine-grained) per layer, top-8
  routed per token by token-choice router `Linear(d→160)` with
  aux-loss-free per-expert bias balancing + aggregate-entropy balance term
  (form from `SUPERADAPTIVE.md:134-143`).
- **Why this avoids our measured inert-router failure.** MEASURED: the
  1-expert router's softmax is the constant 1.0, output bit-identical
  after 500× weight randomisation, router grad exactly 0 in 12/12 blocks
  (`ROUTER-INERT.md:12-32`). A top-8-of-160 router has a non-degenerate
  softmax by construction; the launch gate (§11) re-runs the
  `ROUTER-INERT.md:103-117` test shape (randomise router → output must
  move; router grad norm >0) plus a MissingReport counter on router
  gradient from step 0. Fine-grained experts + shared expert follow the
  DeepSeekMoE design pattern (DECISION); the in-repo precedent that MoE
  at frontier scale carries quality is DeepSeek-V2's 236B-total/21B-active
  result as recorded in `FRONTIER-IDEAS.md:113-115`.
- **Honesty:** our only local multi-expert measurement is negative:
  16 experts top-2 = −0.0011 BPB for ×1.5–2 step time, classified a loss
  at 191M (`ROUTER-INERT.md:61-71,86-88`). The 33B MoE is therefore a
  sufficient-scale DECISION gated by an isoFLOP pilot (§11, gate F1):
  if a ≥1B-active MoE pilot does not beat its dense twin by >0.01 BPB,
  the headline column falls back to dense FFN at 3B active and the 33B
  total is dropped. Architecture does not get to assert this.

## 3. Unified native tokens

One causal stream. Text tokens are vocab ids; image/audio/video patch
positions are stream positions with placeholder ids whose embeddings are
replaced by encoder outputs before block 0 (mechanism MEASURED in the
existing projector seam, `NATIVE-MULTIMODAL.md:114-126`).

### 3.1 Text vocab (DECISION: 65,536, fertility-gated)

MEASURED: 64k vocab gives −11.01% tokens on held-out at +2.19% params vs
32k (`STACK.md:31`), but the binding final-mix gate (≥10.0% fewer tokens
on retrain, else reopen) is PENDING (`STACK.md:31`). DECISION: keep
65,536 = 65,504 BPE rows + 32 reserved marker ids (65504–65535). Existing
9 markers keep ids 65527–65535 (MEASURED, `NATIVE-MULTIMODAL.md:87-90`);
new markers take the free slots below. Cost of 32 reserved rows is 32
fewer BPE merges; measured analog: 9 rows moved held-out count by 9 tokens
(`NATIVE-MULTIMODAL.md:96-99`) — negligible, but the fertility gate still
runs on the final mix before any corpus is encoded.

| Marker id (DECISION) | Meaning |
|---|---|
| 65526 | `<\|image\|>` (span = next 1024 positions) |
| 65525 | `<\|audio\|>` (span = next 25 positions per 2s block, §3.3) |
| 65524 | `<\|video\|>` (span = next 256 positions per tubelet) |
| 65523 / 65522 | `<\|tool_call\|>` / `<\|tool_result\|>` |
| 65521 / 65520 | `<\|episode_write\|>` / `<\|episode_read\|>` |
| 65504–65519, 65527–65535 | reserved / existing 9 structural markers (MEASURED ids) |

### 3.2 Image (MEASURED design, gate failed at smoke budget)

512×512, patch 16×16 → **1024 tokens/image** (`NATIVE-MULTIMODAL.md:9-11`),
native encoder 1,989,376 params at d=768 (MEASURED instantiation,
`NATIVE-MULTIMODAL.md:152-164`), scaled out-projection `256·d` at larger d.
Learning gate FAILED at 2000-step smoke (exact_val 0.0 both arms,
`NEXT-MODEL-ARCH-v3.md:346-354`); inclusion at any scale requires the
named lever (checkpoint-init / longer / curriculum) to pass B≥80%
(`NATIVE-MULTIMODAL.md:457-460`) first. Patch-8 (4096 tok) stays a gated
variant only (`NATIVE-MULTIMODAL.md:249-253`).

### 3.3 Audio (DECISION — no NATIVE-AV doc exists; designed here)

16 kHz audio, 64 mel bins, hop 160 (10 ms/frame). One audio token per
8 frames = **80 ms → 12.5 tokens/sec**. Token input vector = 8 frames ×
64 mel = 512 values → proj to width 256 → causal temporal mixer over
2 s blocks (25 tokens; causal because audio is a stream, unlike images)
→ out-proj `256·d`. Encoder params (ESTIMATE, same mixer form as image):
131,072 + 2×789,760 + 256·d ≈ 2.24M at d=2048. Rationale: 12.5 tok/s is
~3× the text-token rate of speech (~3–4 tok/s at 150 wpm), fine enough
for tone/prosody cues (the capability Astra's announcement describes)
without spending image-scale budgets. Ablation gate at 25 and 50 tok/s
in §11.

### 3.4 Video (DECISION — joint tubelets, tiered fps)

Base policy: sample **2 fps**; one tubelet = 4 consecutive sampled frames
(2 s span) × spatial patch 32×32 on 512×512 (16×16 grid) = **256 tokens
per tubelet = 128 tokens/sec = 64 effective tokens per sampled frame**.
Tubelet input 4×32×32×3 = 12,288 values → proj 256 → 2-layer
spatiotemporal mixer over the 256 positions → out-proj.
Revisit policy (budget-charged, §5): selected segments ≤30 s re-encoded
at 8 fps, patch 16, tubelet 4 → 2048 tok/s (61,440 tokens per 30 s
revisit). This mirrors Astra's disclosed design (joint encoding +
higher-fps revisit, §0) with explicit rates Astra does not publish.

### 3.5 Token rates (arithmetic)

| Stream | Rate (DECISION) | Per hour |
|---|---|---|
| Text (64k vocab) | ~3.64 B/tok MEASURED at 32k (`SCALING-LADDER.md:26` bytes/token 3.63578); 4.09 at 64k if fertility gate holds (`TOKENIZER-64K-DECISION.md:153` via `STACK.md:31`) | — |
| Image | 1024 tok / 512×512 image (MEASURED design) | — |
| Audio | 12.5 tok/s | **45,000** |
| Video (base 2 fps) | 128 tok/s | **460,800** |
| **1 h audio + 1 h video** | 140.5 tok/s | **505,800 tokens** |

505,800 tokens/hour ⇒ ~7.9 hours of AV fits a 4M stream, ~31 hours a 16M
stream (arithmetic from §4 claims). This is the long-video budget the
needle gate (§11) is run against.

## 4. Context system (4M / 16M scoped)

Four tiers (DECISION composition of measured parts): KDA recurrent state
at all KDA layers + exact SWA window 8192 in CSA/HCA layers + CSA selected
compressed entries (512/round) + HCA dense latents over the whole stream.
Bytes use v3 formulas (`NEXT-MODEL-ARCH-v3.md:199-207`): KV/token/layer
512 B bf16 at n_kv=2; KDA state/layer = heads·64·64·4 B fp32; SWA/layer =
8192·512 B; HCA/layer = (T/128)·512 B bf16; CSA KV/layer = (T/4)·256 B
fp8; CSA indexer keys/layer = (T/4)·64 B fp8. Workspace = CSA layers ×
512 × 512 B.

| Bytes (MiB) | 200M @4M | 200M @16M | 7B @4M | 7B @16M | 33B @4M | 33B @16M |
|---|---:|---:|---:|---:|---:|---:|
| KDA state (VRAM) | 1.1 | 1.1 | 19.5 | 19.5 | 8.0 | 8.0 |
| SWA 8192 (VRAM) | 24.0 | 24.0 | 104 | 104 | 64 | 64 |
| HCA latents bf16 (VRAM) | 45.8 | 183.1 | 198.4 | 793.5 | 122.1 | 488.3 |
| Selected workspace (VRAM) | 0.75 | 0.75 | 3.25 | 3.25 | 2.0 | 2.0 |
| **Context VRAM total** | **71.7** | **208.9** | **325.2** | **920.3** | **196.1** | **562.3** |
| CSA KV fp8 (off-GPU) | 732.4 | 2,929.7 | 3,173.8 | 12,695.2 | 1,953.1 | 7,812.5 |
| CSA indexer keys fp8 (off-GPU) | 183.1 | 732.4 | 793.5 | 3,174.3 | 488.3 | 1,953.1 |
| **Off-GPU total** | **915.5** | **3,662.1** | **3,967.3** | **15,869.5** | **2,441.4** | **9,765.6** |

200M @4M row reproduces v3's measured ledger (71.7 MiB context VRAM
excluding weights; v3's 0.477 GB included bf16 weights,
`NEXT-MODEL-ARCH-v3.md:217`). Caveats, load-bearing: (1) indexer-key
storage uses the 64 B/entry formula; a literal 512 B/entry store is 8×
larger — 6.35 GiB at 7B/4M, 3.91 GiB at 33B/4M (v3 caveat,
`NEXT-MODEL-ARCH-v3.md:221-224`); the stored key shape must be pinned
before any RAM-tier claim. (2) fp8 CSA/HCA storage error is unmeasured.
(3) No exact attention beyond the trained 4096 RoPE range is claimed
until a needle gate passes; the 8192 window already doubles it.

**Scoped claim (verbatim form, rescaled):** *"16M-token stream
processing at ~0.56 GiB context VRAM on the 33B shape (excluding weights
and expert cache): KDA recurrent state (8.0 MiB, fp32) and an exact
8,192-token sliding window stay resident with dense HCA latents
(488.3 MiB bf16 at 16M); CSA compressed KV and indexer keys live fp8
off-GPU (9.77 GiB at 16M); no exact attention beyond the trained
4,096-token RoPE range is claimed until a needle gate passes on a
compression-trained checkpoint."* The 200M/4M sentence is v3's verbatim
sentence (`NEXT-MODEL-ARCH-v3.md:229-235`).

Decode core at 4M (ESTIMATE, v3 formula `4·heads·64·keys`, keys CSA
8,704 / HCA 39,442 per layer): 200M 443.7 MFLOP/tok (MEASURED ledger,
`NEXT-MODEL-ARCH-v3.md:218`); 7B 7,691 MFLOP/tok (CSA 107.0×13 + HCA
484.7×13); 33B 3,155 MFLOP/tok (CSA 71.3×8 + HCA 323.1×8); indexer
amortised +104 / +64 MFLOP/tok at 7B/33B. HCA keys grow ∝T, so decode
core at 16M is ~3.4× the 4M HCA term — stated, not hidden.

## 5. Elastic compute (one external budget λ)

Design from `SUPERADAPTIVE.md` (DESIGN only there; no claim adaptivity
works, `SUPERADAPTIVE.md:3-6`). Unit: MFLOP-equivalents/token, budget
`B0 ≈ 2·N_active` per token (MEASURED check at 191M: 398 MFLOP/token
≈ 2N, `SUPERADAPTIVE.md:56-61`). λ is **external, fixed per batch, never
learned** — MEASURED reason: learned aux weights collapse to floor
(`SUPERADAPTIVE.md:126-130`). Budget-conditioned training:
λ ~ LogUniform(λ_target/4, λ_target·4), 16-bucket budget embedding
(`SUPERADAPTIVE.md:164-179`). Hard per-token cap `B_cap` in priority
order (base → tape → store → loop passes → JEPA drafts → sparse blocks),
≈2.26×B0 at 191M by the stated formula (`SUPERADAPTIVE.md:256-266`);
recomputed per shape, never copied.

Subsystems admitted, each behind its measured gate — this doc does not
propose enabling any of them by default:

| Subsystem | Cost/token (ESTIMATE, rescaled formulas) | Gate before enable |
|---|---|---|
| MoR per-token pass routing (S1) | (passes−1)·L_loop·C_block; ≈199 MFLOP/extra pass at 191M (`SUPERADAPTIVE.md:86`) → at 33B, looping the middle half (16 layers… block ≈ 2·(attn+shared+8 experts)≈200 MFLOP) ≈ 3.2 GFLOP/extra pass | **OFF in pretrain.** MEASURED: production loops REJECTED for pretrain on real text (LOOP 1.753/1.938 vs DEEP 1.566 BPB; pass curve degrades past P2; `LOOP-REALTEXT.md:89-93,153-160`). MoR enters only as midtrain/SFT arm and must pass the dominance criterion: beat FIXED at ≤1.0·B0 by ≥0.010 BPB, CI excludes −0.005, 3 seeds (`SUPERADAPTIVE.md:208-214`). Literature: MoR isoFLOP Pareto win at 135M–1.7B (`FRONTIER-IDEAS.md:296-313`, top-5 #1 `:389-390`) — our form failed locally, literature does not override that. |
| MoBA-style block gating (S2) | m=32 blocks ≈25.2 MFLOP/token at 191M/4 GQA layers (`SUPERADAPTIVE.md:87`), rescale by compressed-layer count | **OFF.** MEASURED: block-mass gate fails 0/4 layers, oracle fails 3/4 (`GQA-SHARP.md:12-18`); re-enable only if the same sharpness protocol passes ≥3/4 layers on the new checkpoint (`SUPERADAPTIVE.md:101-112`). In this design CSA's KL-trained indexer replaces mean-pooled block scores, but that is a hypothesis gated by the same protocol, not a pass. |
| Tape read/write (S3) | ≈0.26 MFLOP/token @2048 cells at 191M (`SUPERADAPTIVE.md:88`) | Background-cheap; usage bands not λ price (`SUPERADAPTIVE.md:93-99`). Content tape in-distribution only (§6). |
| IVF store probes (S4) | ≈0.25 MFLOP/token at 4M p=64 (`SUPERADAPTIVE.md:89`); **wall measured 6.3× slower than exact scan** in NumPy (`INFINITE-CONTEXT.md:53-55`) | GPU-wall measurement gate (§11). FLOP-eq pricing understates wall — stated. |
| Video revisit / patch pruning (S6) | −(1−f)·(tokens/image)·B0 saved (negative cost, `SUPERADAPTIVE.md:91`) | Image-text eval at matched tokens (§11); separate run shape today. |
| MTP heads (train-time only) | +3–5% train params for D=1 (ESTIMATE, `FRONTIER-IDEAS.md:102-103`); dropped at export | MEASURED local refutation at 17.8M (separate heads neutral +0.0064 BPB but +137% step time; acceptance 2.87–10.84% vs 40% threshold, `STACK.md:38`) vs literature ADOPT (+12–17% code @13B, DeepSeek-V3 85–90% acceptance, `FRONTIER-IDEAS.md:88-94`). Gate: separate-heads arm at ≥200M scale with acceptance ≥40% before speculative decode is enabled (`STACK.md:133` P1 rule). Until then: flag off. |

Test-time scaling claim allowed only in this form: *if* MoR passes its
dominance gate at train scale, inference may spend extra passes/blocks
under the same λ conditioning; pass counts beyond the trained count are
never claimed (MEASURED hazard: untrained-pass extrapolation,
`LOOP-REALTEXT.md:119-130`).

## 6. Memory & agency

- **Episodic IVF store (KeyStore).** Block-causal index (blocks of 256,
  block enters only when complete; leakage test = flip-future-tokens
  bit-identity, `INFINITE-CONTEXT.md:99-107`), k=1024 centroids,
  p=16 train / p=64 recall. MEASURED offline recall: 1.000 @3.79% scan
  (p=64) and 0.910 @0.75% scan (p=16) on real keys (`STACK.md:35`);
  GPU wall UNKNOWN (`STACK.md:35`).
- **Written by the model at inference (DECISION mechanics):** when a
  256-token block completes, the model may emit `<|episode_write|>`
  followed by ≤64 summary tokens; the block (ids + summary + pooled key)
  is appended append-only. `<|episode_read|>` triggers probe retrieval
  whose results enter the stream as `<|tool_result|>`-typed context.
  Writes are block-causal by construction (a block is indexable only
  after its last token). Cross-session persistence (DECISION): the store
  is a durable per-namespace (user/project) on-disk index + chunk store;
  sessions reopen it read/write; compaction = offline IVF rebuild;
  deletion = namespace wipe. No persistence claim is measured yet (§11
  gate F8). Index keys must be discriminative by construction: MEASURED
  that JEPA latents are not (0/148 paraphrase retrieval,
  `INFINITE-CONTEXT.md:28-33`), while IDF-weighted lexical keys retrieve
  512/512 at exact scan (`INFINITE-CONTEXT.md:163-167`). Store keys in
  this design are pooled hidden states *trained with a retrieval loss*,
  gated by the same needle protocol — not assumed.
- **Tape working memory.** MEASURED: learns copy/reverse in-distribution
  at full scale (exact ≥196/200), extrapolation exact 0/200 @64 every
  arm (`NEXT-MODEL-ARCH-v3.md:337-343`). DECISION: tape = in-distribution
  working memory only, flag experimental, writes masked at patch
  positions (`NATIVE-MULTIMODAL.md:520-523`), never a length
  extrapolator.
- **Tool execution with verifiable checkers.** Tool calls/results are
  stream tokens (`<|tool_call|>`, §3.1); execution is external and the
  result returns as context. Rewards (training, §9) come from programmatic
  checkers over the 8 harness families (rename/shell/sort/create/regex/
  json/fix_test/csv; 288 tasks, 238 train/50 heldout, MEASURED supply in
  `BEST-DATA.md:80-83`) — checker-verified generation measured at
  9.4 docs/s sort, 9.2 docs/s edit (`BEST-DATA.md:209`).

## 7. JEPA / planning: measured-gated auxiliary, currently OFF

This design does not claim JEPA works. MEASURED record: faithful gate
fails (gold d6 best 0.109 vs 0.70 required; predicted d6 0.030–0.042,
`JEPA-FAITHFUL.md:281-285`); predictor isolation recovers MSE (0.088/0.093
≤ faithful 0.113) but predicted d6 stays at chance (0.037/0.048,
`JEPA-FAITHFUL.md:390-419`); v4 rollout curriculum still fails
(pred d6 0.083/0.068, sequential MSE pos6 0.681/0.418; verdict "stop the
JEPA line", `JEPA-FAITHFUL.md:501-518`). v3.1 removed JEPA params, weight
0 (`NEXT-MODEL-ARCH-v3.md:322-334`).

Re-enable evidence required (all must hold, `§11` gate F6): on a
trained-from-scratch CSA/HCA stack — (a) predictor rollout MSE at pos6
≤0.15 (v4: 0.681/0.418, fail by 3–4×); (b) predicted-chain d6 ≥0.30
(v4: 0.083/0.068); (c) gold-chain d6 ≥0.70; (d) isoFLOP BPB
non-inferiority delta ≤+0.01 with the aux on. Until then planning is
done by extra MoR passes (if gated in, §5) and tool-use search external
to the weights — explicitly not by a JEPA predictor.

## 8. Quantization & serving (ESTIMATE arithmetic)

Quantization: ternary-native QAT, block-0 (and encoder first projections)
int4, factored embed rank 128 (`STACK.md:29`; patch-proj int4,
`NATIVE-MULTIMODAL.md:503-504`). Honest bits/param for L layers with one
int4 block: `((L−1)·2 + 4)/L`. MEASURED caveat: ternary parity shown only
at ≥1.3B params / 100B tokens; <600M pays +0.23–0.33 nats even at
100–300B tokens (`SPARSE-35B.md:41`). The 7B/33B columns clear both
thresholds on paper; parity is still a gate (post-export BPB delta,
§11 F7), not an assumption — at 200M the tax is expected and density
claims must carry it.

| Export | 200M | 7B dense-equiv | 33B sparse |
|---|---|---|---|
| Total params | 200,595,294 | 6,971,610,112 | 33,332,666,368 |
| Bits/param (formula above) | 2.1667 | 2.0385 | 2.0625 |
| **Export bytes** `N·bits/8` (ESTIMATE) | **54.3 MB** | **1,776 MB** | **8,594 MB** |
| Active bytes/token bf16 (ESTIMATE) | 0.40 GB | 13.94 GB | 5.46 GB (2.73B×2) |
| Forward FLOPs/token `2·N_active` (ESTIMATE) | 0.40 GFLOP | 13.94 GFLOP | 5.46 GFLOP |
| Compute ceiling @29.10 TFLOP/s (ESTIMATE*) | 72,534 tok/s | 2,087 tok/s | 5,328 tok/s |
| Batch-1 BW ceiling @896 GB/s (ESTIMATE*) | 1,889 tok/s | 63 tok/s | 158 tok/s (resident) |

\* Anchors, stated transparently: 29.10 TFLOP/s is the MEASURED median
*training* rate at 191M (`SCALING-LADDER.md:13-14`), used here as an
upper-bound decode proxy exactly as `SPARSE-35B.md:127-134` did; 896 GB/s
is a spec-sheet-class bandwidth ESTIMATE from that doc, unmeasured here.
Bandwidth row = `896e9 / (active bf16 bytes + KV/HCA read bytes/token)`
with KV read at 4M context (SWA ring + all HCA latents,
`NEXT-MODEL-ARCH-v3.md:76-88` shapes). For the 33B column, cold-paged
experts add a ceiling: active routed experts = 415 MB/token ternary
(8×32×6,291,456 params × 2.0625/8, arithmetic); at 5 GB/s NVMe
(ESTIMATE, `SPARSE-35B.md:133`) ≈ **12 tok/s cold**, rising with cache
locality (`SPARSE-35B.md:134`). Sensitivity: at 10% int4 share bits =
2.2 and every export byte figure scales ×(2.2/bits). No tok/s number
here is MEASURED; the table is a scaling ruler for whatever serving
hardware the sufficient-compute premise provides.

## 9. Training curriculum

### 9.1 Pretrain mix (BEST-DATA scaled, DECISION shares)

Base shares MEASURED as the prior decision: web+math 72% / code 18% /
chat 6% / agent 4% of seen tokens (`BEST-DATA.md:9-16`). At sufficient
scale the web umbrella gives 10 points to native AV (image 6% — the
share costed at `NATIVE-MULTIMODAL.md:377-382` — audio 2%, video 2%):

| Share of D | 200M (D=4.01B) | 7B (D=140B) | 33B (D=210B) |
|---|---:|---:|---:|
| Web+math 62% | 2.49B | 86.8B | 130.2B |
| Code 18% | 0.72B | 25.2B | 37.8B |
| Chat 6% | 0.24B | 8.4B | 12.6B |
| Agent 4% (seen) | 0.16B | 5.6B | 8.4B |
| Image patches 6% | 0.24B (≈235k images) | 8.4B (≈8.2M images) | 12.6B (≈12.3M images) |
| Audio 2% | 0.08B (1,778 h) | 2.8B (62,222 h) | 4.2B (93,333 h) |
| Video 2% | 0.08B (174 h) | 2.8B (6,076 h) | 4.2B (9,114 h) |

Agent seen is capped at 4× MinHash-effective unique pool (pre-registered
rule, `SCALING-LADDER.md:167-168`); MEASURED keep rates are 18.9% of
submitted tokens (sort) and 3.0% (edit) (`BEST-DATA.md:209`), so the 4%
share at 7B/33B is a generation-capacity commitment, gated: whatever the
generators cannot supply at ≤4 epochs is cut to web, documented, never
backfilled with a 5th epoch.

### 9.2 Stages and gates (each stage must pass before the next)

| Stage | Content | Gate (metric / threshold) |
|---|---|---|
| 0. Pilot scale-probes | ≥1B-active MoE-vs-dense isoFLOP pilot; CSA/HCA indexer-KL warm-up measurement; needle protocol on compression-trained ckpt | F1 MoE >0.01 BPB over dense twin; F3 needle (§11) |
| 1. Pretrain | Mix §9.1, window 4096, KDA detached carry across windows (`NATIVE-MULTIMODAL.md:367-373`), loops OFF, JEPA OFF, MTP flag-off arm only | Reload-scored BPB (C1 discipline); multimodal smoke B≥80% exact line (`NATIVE-MULTIMODAL.md:457-460`) before image share counts as trained; audio/video smokes (§11 F5) |
| 2. Midtrain | Agent trajectories + synthetic algorithm families (8 harness families, programmatic checker-verified) at DECISION mix 60% web/code replay / 25% agent trajectories / 15% synthetic algorithmic; MoR arm trained here (not pretrain) | Agent cells pass@1 (csv/json/sort harness shape, SFT-proven 3/3 `STACK.md:40`); synthetic depth d2/d3 diagnostic only until d6 passes some form (`SUPERADAPTIVE.md:199-202`) |
| 3. Full-body SFT | `trainable="all"` + oracle synthetic (MEASURED proven form, `STACK.md:40`) | Format cells + held-out task identities disjoint |
| 4. RLVR/GRPO | Verifiable rewards only: checker tasks (§6), exact-match math/code; GRPO no critic (`FRONTIER-IDEAS.md:320-322`: MATH 51.7% @7B as literature scale reference) | Reward lift **and** post-ternary-export delta ≤0.01 BPB (`FRONTIER-IDEAS.md:336-337` cheapest test; `STACK.md:40` retention risk) |

## 10. Versus an Astra-like frontier dense model

Per axis, with the metric and the label. "Beats" means beats on that axis
under the stated metric — not overall superiority.

**Where this design beats (structural axes):**

| Axis | Metric | This design (ESTIMATE unless MEASURED) |
|---|---|---|
| Density (export bytes) | Bytes at capability class | 33B total exports 8,594 MB ternary vs 66.7 GB bf16 dense at the same total params — 7.8× smaller (arithmetic). Even the 7B dense-equiv column is 1,776 MB vs 13.9 GB bf16 (7.8×). |
| Scoped stream bytes | Context VRAM+off-GPU at 4M/16M (§4 table) | 196 MiB VRAM + 2.44 GiB off-GPU at 4M (33B); full-KV dense at this geometry would be tens of GB VRAM and is not claimed by anyone honestly. Astra's announcement discloses no context length (§0), so this axis is claimed against full-KV arithmetic, not against Astra. |
| Cost per token (active compute) | Forward MFLOP/token | 5,464 MFLOP (33B active) vs 13,943 MFLOP (7B dense-equiv) — 2.55× fewer active FLOPs at the 7B-equivalent capability target (target gated by F1/F2, §11; arithmetic itself is exact). |
| Long-video budget | Stream tokens per hour AV | 505,800 tok/h (§3.5) ⇒ 1 h video + 1 h audio in one 4M stream with ~3.5M tokens to spare; Astra discloses joint encoding but no rate (§0), so the comparison is against the budget arithmetic, gated by F4 needle recall. |
| Persistence mechanics | Cross-session retrieval of session-1 facts | Durable block-causal episode store reopened across sessions (§6, DECISION). Astra's persistent mode (§0) is within-request hours-long work; cross-session episodic store is a different mechanism. Claim gated by F8 (≥0.90 recall), currently unmeasured. |

**Where this design does not beat (stated plainly):**

1. **Absolute knowledge/reasoning at equal scale.** If Astra-class models
   are trained with more/better data and RL at their scale, they win on
   capability benchmarks (their Terminal-Bench 67.3%, AA 64.0 are §0
   PRIMARY numbers; we have no comparable measured numbers at any size
   in this doc). Architecture alone does not fix a data/RL gap.
2. **Multimodal perception quality today.** Our image learning gate
   failed at smoke budget (MEASURED, §3.2) and audio/video encoders are
   designed here, not built or measured. Astra's announcement describes
   working native AV perception; ours is a design with gates.
3. **Elastic-compute benefits.** Loops were rejected for pretrain on
   real text (MEASURED, §5) and MoBA-style selection failed 0/4 layers
   (MEASURED, §5). Until the §11 gates pass, elastic compute is a
   hypothesis with off-switches, and a fixed-compute dense model that
   simply spends its budget may match or beat us per dollar.

Sufficient data + compute + RL does most of the work in any of these
columns. This architecture is an efficiency/context/agency multiplier —
it changes bytes, active FLOPs, stream length, and memory mechanics per
unit of capability — it is not a capability guarantee.

## 11. Falsification gates

Each gate kills or demotes the claim named. "FAIL" outcomes are recorded
with the same prominence as passes (the repo's gate discipline).

| # | Claim | Metric / threshold | Test |
|---|---|---|---|
| F1 | 33B MoE beats dense at isoFLOP | >0.010 BPB at ≥1B-active pilot, 3 seeds, CI excludes 0 | Paired pilot, equal tokens/FLOPs; else headline falls back to 3B dense active (§2.2) |
| F2 | MoE router is live (not inert) | Router grad norm >0 every block; output changes under 500× router randomisation | `ROUTER-INERT.md:103-117` test shape + MissingReport counter from step 0 |
| F3 | 4M/16M scoped stream claim | Needle recall ≥0.90 @≤5% scan at distances 4k/64k/1M on compression-trained ckpt (4096-window needle exact ≥99%) | INFINITE arm-A protocol (`INFINITE-CONTEXT.md:20-26` gates: best was 0.902 @6.07% scan — narrow fail to beat); failure ⇒ scoped sentence shrinks to window-only form |
| F4 | Long-video retrieval | Paraphrase needle recall@5 ≥0.90 in 1 h AV stream (505,800 tok) | Arm-A protocol over AV tokens, not text |
| F5 | Audio/video tokenization sufficient | Audio: word-error proxy / speaker-attribution exact ≥80% on 2 s clips at 12.5 tok/s (vs 25/50 tok/s arms); Video: highlighted-action exact ≥80% at base 2 fps | Smoke protocols mirroring `NATIVE-MULTIMODAL.md:457-460` (B≥80%, A≤2%, shuffled≤5%) per modality |
| F6 | JEPA re-enable | §7 (a)–(d) all hold | Faithful-form protocol on CSA/HCA stack; any miss ⇒ JEPA stays weight-0, params absent |
| F7 | Ternary export preserves quality | Post-export BPB delta ≤0.01 vs fp master at 7B/33B (200M exempt: tax expected, density claim must carry measured delta) | Export audit + reload-scored eval (`STACK.md:40` retention gate) |
| F8 | Cross-session persistence | ≥0.90 recall of session-1 episode facts in a fresh session, zero leakage of future blocks | Episode-write/read protocol + flip-future bit-identity (`INFINITE-CONTEXT.md:103-107`) |
| F9 | MoR test-time scaling | Dominance criterion `SUPERADAPTIVE.md:208-214` at train scale before any inference pass-count claim | FIXED vs ADAPTIVE curves vs measured cost (§5) |
| F10 | MTP speculative decode | t+2 acceptance ≥40% at ≥200M scale, separate-heads arm | `STACK.md:38` local failure shape re-run at scale; else heads stay dropped |
| F11 | Agent-per-dollar | pass@1 per $ on held-out harness identities ≥ fixed-compute baseline at matched measured cost | 3-cell + 8-family held-out cells (§9.2 stage 2/4) |

"Better in everything" is disprovable per axis above; §10 lists the axes
where this design does not claim superiority regardless of gates.

## Appendix: not claimed

- No tok/s, BPB, or benchmark number for the 7B/33B columns is measured;
  all are ESTIMATE arithmetic under stated formulas or DECISION targets.
- CSA/HCA builder kinds, audio/video encoders, episode-write mechanics,
  and the GPU IVF wall are P2/build work with named gates.
- The 600M-under-our-constraints recommendation
  (`SCALING-LADDER.md:181-199`) is superseded only under this doc's
  sufficient-scale premise; it remains the right answer for the local
  machine.

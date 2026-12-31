# Total technology stack spec — next model

Date: 2026-12-12. Documentation only. **v3.1 amendment 2026-12-12:** rows 3 (loops), 4 (tape), 5 (JEPA), 8 (multimodal) and §2a total updated to measured verdicts (`NEXT-MODEL-ARCH-v3.md` §7); all else unchanged. Evidence base read this session (all
cited file:line below verified by reading): `NEXT-MODEL-ARCH-v2.md` incl. §6
v2.1 JEPA amendment (`:227-321`), `NEXT-MODEL-DATA.md`, `BEST-DATA.md`,
`NEXT-MODEL-GATES.md`, `FRONTIER-IDEAS.md`, `RANK-CHOICE.md`,
`TOKENIZER-64K-DECISION.md`, `NATIVE-MULTIMODAL.md`, `INFINITE-CONTEXT.md`,
`GQA-SHARP.md`, `JEPA-FAITHFUL.md`, `JEPA-INTEGRATION.md`, `LOOP-INJECT.md`,
`TAPE-REVERSE.md`, `PYRAMID-IVF.md`, `SUPERADAPTIVE.md` (budget design),
`MTP-DEAD.md`/`MTP-LOOPS-BYTES.md`, `LOOP-DEQ.md`, and the four openspec
proposals (`step-jepa-segments`, `loop-input-injection`, `tape-content-read`,
`pyramid-ivf`, all under `openspec/changes/`).

Existence checks: `research/SCALING-LADDER.md` **absent** (no such file) →
§2 second size is a DECISION shape, labelled as such. `research/ADAPTIVE-LOOP.md`
**absent** → super-adaptive verdict PENDING. `research/LOOP-DEQ.md` present,
verdict lines still `TBD` (`:108-117`) → DEQ PENDING.

Status vocabulary: **PROVEN** = measured win on disk at relevant scale;
**INTEGRATED** = code exists behind flag/config, benefit at production scale
unproven or pending; **PENDING** = gate named, no measurement yet;
**REFUTED-at-current-form** = measured fail in the form tried; a different
form may re-enter only through its named gate.

## 1. Layer table (bottom-up)

| # | Layer | Role in one line | Status (evidence) | Param overhead | Compute multiplier | Key risk |
|---|---|---|---|---|---|---|
| 1 | Quantization / TSCT: ternary-native QAT (`weight_qat="ternary_native"`), NVFP4 lowbit, factored embed rank 128, block 0 int4 attention; TSCT FFN rank **OFF in P4 base** | 2.17 bits/param avg export; the compression that makes everything else affordable | **INTEGRATED** (production dense path alive at rank 256, 17.8M model `RANK-CHOICE.md:10-11,53-54`; ternary parity cost measured). TSCT under MoE **dead code-path today** (`RANK-CHOICE.md:28-37`); rank tie 128/256/512 (BPB@800 2.2169/2.2184/2.2103, within 0.0081) is 1-seed screening → rank 128 **PENDING 3-seed** (`RANK-CHOICE.md:110-118`) | 0 extra (compression, not addition); threading rank128 through MoE SwiGLUs would *cut* ~134M (`NEXT-MODEL-ARCH-v2.md:65-67`) — a different model | ~1.0× dense-eq; export 16→2.17 bits ≈ 7.4× smaller | Block-0 bug: int4 attention linears but FFN factors still swap at `factor_bits=2` on the built model (`RANK-CHOICE.md:39-44`) — fix in P2 |
| 2 | Backbone: 12 layers, d=768, `["kda","kda","gqa"]` tiled (8 KDA + 4 GQA), `n_heads=12`, `n_kv=2`, `head_dim=64`, `d_ffn=3072`, vocab 65,536 (conditional, row 2b) | KDA carries context in O(1) state; GQA gives exact attention every third layer | **PROVEN** as the trained shape (191,351,292 @vocab 32768 `configs/train138m.toml:9-14` via `NATIVE-MULTIMODAL.md:392`; pattern "measured mix" `NATIVE-MULTIMODAL.md:191-195`) | base | 1.0× (reference; B0 ≈ 398 MFLOP/token @W=2048, arithmetic `SUPERADAPTIVE.md` §1) | Trained window 2048/4096 only; RoPE distances past trained range unverified (row 7) |
| 2b | Vocab 65,536 (BPE 65,527 + 9 markers), embed rank stays 128 | −11.01% tokens on held-out at +2.19% params | **INTEGRATED-conditional**: fertility gate pass on primary measurement (−11.01% ≥5%, +2.19% ≤3% `TOKENIZER-64K-DECISION.md:8-13`), but **binding final-mix gate PENDING**: retrain on final mix, hold ≥10.0% fewer tokens vs shipped 32k or decision reopens (`TOKENIZER-64K-DECISION.md:193-203`); pure-vocab effect only −4.52% on EN/math slice (`:99-105`) | +4,193,024 vs 32k atomic (embed `a` 8,388,608 `TOKENIZER-64K-DECISION.md:144-148`) | −11% tokens to encode/train per byte (if gate holds) | Fertility ≠ BPB: no BPB claim licensed (`TOKENIZER-64K-DECISION.md:159-179`) |
| 3 | Loops: residual + per-pass input injection (`h ← Block(h+x)`), **no post-LN**, fixed trained passes P=3, window middle-half blocks [3:9] (DECISION), per-pass CE `loop_loss_weight=0.5` | Reuse one block stack for depth without new params | Form **MEASURED at proto** for seen depths (d2 .773 / d3 .377, 4000 steps 3 seeds vs proto-token .381/.146 `LOOP-INJECT.md:248-256,297-300`); **depth generalization REFUTED-at-current-form** (best d6 .047/d8 .033, all forms at chance `LOOP-INJECT.md:284-288`); equal-params loses to DEEP-WIDE (`NEXT-MODEL-ARCH-v2.md:25`). Window [3:9] **unmeasured for winning form**; DEQ damped form (sigmoid gate shared across passes, spectral cap ≤1.0, convergence stop) **PENDING verdict** (`LOOP-DEQ.md:117-126` TBD); production residual-loop `h+x` wiring check still owed (`NEXT-MODEL-ARCH-v2.md:24`); **real-text pretrain REJECTED** — LOOP BPB 1.753/1.938 vs DEEP 1.566, pass curve degrades past P2, state RMS 4.4→120.7, so loops are **OFF in pretrain base by default** and fixed-6 B-none is SFT/research-only (`LOOP-REALTEXT.md:89-93,119-149,153-160`; v3.1 2026-12-12) | +3,846 (LoopGates+PassSignals, `NEXT-MODEL-ARCH-v2.md:48`) | P=3 on 6/12 blocks = **2.0×** forward (arithmetic: (6×3+6×1)/12); adaptive exit (row 10) is the cap, PENDING | Claiming "loops fixed" from seen depths — the exact dissociation measured (`LOOP-INJECT.md:286-288`); untrained-pass extrapolation hazard (ω rows =1.0, `LOOP-INJECT.md:264-269`) |
| 4 | Tape / RTI: content-addressed shared bank, one per sequence, sequential write (cell s ← position s), causal cosine read, α=0.1 learned read; `tape_cells=2048`, cells ≥ seq_len enforced | Per-sequence scratchpad readable by content, not by head locomotion | **INTEGRATED behind flag** (`NEXT-MODEL-ARCH-v2.md:28`); proto: read load-bearing in-distribution (copy exact16 195→13 zeroed `TAPE-REVERSE.md:213-225`); **length extrapolation REFUTED**: 0/200 exact at 64/128 both forms, training coverage 4–32 moved wall 16→32 for both equally — "tape is irrelevant to length extrapolation" (`TAPE-REVERSE.md:438-449`); **in-model BPB test PENDING** (`NEXT-MODEL-ARCH-v2.md:188`) — **now measured at production scale: in-distribution working memory only** (copy exact ties shift/attention, ablation no-op on copy; reverse content exact 200/200 confounded by seed/cells; extrapolation exact 0/200 @64); flag stays experimental, no pretrain-default claim (`TAPE-PROD.md:29-34,45-47,64-84`; v3.1 2026-12-12) | +1,772,544 projections (`NEXT-MODEL-ARCH-v2.md:45`); cells are state, 0 params | Read ≈ cells×64 MAC/token ≈ 0.26 MFLOP @2048 cells vs B0 398 (arithmetic `SUPERADAPTIVE.md` §1 S3) — FLOP-cheap, gather-wall real | Decorative tape (zero read identical outputs) — watchdog W5; cells<seq_len clamp class (row §3) |
| 5 | JEPA aux: faithful 4-role StepJEPA (E/P/D/R passes over shared backbone, slot width `d_z=64`, K=2, SIGReg), weight **0** (v3.1 2026-12-12: v2 chunked + v3 isolation + v4 curriculum all fail gates; params removed from total), segments = steps | Latent step prediction as a ~1%-of-gradient regularizer that also trains the trunk | Bolt-on form **REFUTED/CLOSED** (predictor identity-equivalent MSE 0.0003, InfoNCE near chance 1.76→1.78, C held-out 1.2910 vs control 1.2898 `JEPA-INTEGRATION.md:313-381`; openspec `step-jepa-segments` is that closed form's proposal). Faithful form **gate FAILED** (B depth6 0.057 vs required ≥0.70 and ≥A+20pts `JEPA-FAITHFUL.md:106-107`); **closed**: v2 chunked pred d6 0.030–0.042 (`JEPA-FAITHFUL.md:281-285`), v3 isolation pred d6 .037/.048 (`:373-385`), v4 curriculum pred d6 .083/.068, verdict stop-the-line (`:501-518`); v2.1 flip condition met on measured gate failure. Default-ON at 0.1 is a **bounded bet**, not evidence: measured harm was at weight 1.0 (B2 1.3095 vs control 1.2898 `NEXT-MODEL-ARCH-v2.md:235-241`); flip to 0 on measured harm at tested weights, never on param count (`:244-247`) | +106,753 faithful at d768 slot-64 (counted tensor-by-tensor `NEXT-MODEL-ARCH-v2.md:261-269`) = 0.05% of model, **removed in v3.1 (weight 0)**; NOT yet wired into `DormouseModel`/trainer, refuses loops/stores today (`:299-303`) — P2 wiring owed | Aux passes on shared backbone; proto-scale train wall Arm B ≈9× Arm A (985s vs 113s/seed, tiny config `JEPA-FAITHFUL.md:192-193`) — production cost **UNKNOWN** until wired | Predictor-precision plateau (MSE 0.11–0.26/dim) + readout length overfit (`JEPA-FAITHFUL.md:150-181`); W3 collapse watchdogs are the containment |
| 6 | Episodic IVF store (KeyStore): block-causal index (blocks of 256, per-block causal mask), k=1024 centroids, probes p=16 training / p=64 recall path, sequential append-only writes | Retrieval over past blocks without quadratic KV | **INTEGRATED behind flag**; recall **PROVEN offline**: 1.000 @3.79% scan p=64 (256/256, read as ≥~0.99) and 0.910 @0.75% scan p=16 on real KDA keys (`PYRAMID-IVF.md:3-7,50-60`); graph-capture refusal + lazy build inside capture noted as integration facts. **GPU wall UNKNOWN**: NumPy p=64 1.518s vs exact GEMM 0.240s, 6.3× slower (`PYRAMID-IVF.md:65-70`) | +197,378 projections (`NEXT-MODEL-ARCH-v2.md:47`); index/store are state | Scan 3.79% @p64 (fraction, not wall) | Causality (future-cell leakage) — closed in code by block-causal fix `NEXT-MODEL-ARCH-v2.md:29`; wall time may eat the win |
| 7 | Sparse attention: exact 8,192-token GQA window + top-m distant 64-token blocks (MoBA-style mean-pooled block scores) over the IVF index | Constant-VRAM long-stream attention beyond the trained window | **REFUTED-at-current-checkpoint / OFF**: `GQA-SHARP.md` gate fails 0/4 layers under both RoPE continuations — best non-oracle mass at ≤10% scan 0.325 (L2 tiled) to 0.940 (L11 global); even oracle fails L2/5/8 at every m to 512 (`GQA-SHARP.md:12-18,170-183`). KDA-only arm also failed (best mass 0.359 `INFINITE-CONTEXT.md:22-26`). Ship state = **window-only** (exact 8192 window + KDA gist, in `SUPERADAPTIVE.md` §1 S2-gate decision). Re-enable gate = same sharpness protocol passes ≥3/4 layers on the **new** checkpoint | 0 (gate only) | If ever on: attention MACs ↓ to (1−sparsity); selection amortised per 64-token block (`INFINITE-CONTEXT.md:75-82`) | Diffuse attention: dilution, not a selector problem, on L2/5/8; single-token spikes missed by mean-pool on L11 (`GQA-SHARP.md:20-42`) |
| 8 | Multimodal encoder: native patch encoder, 512×512, patch 16×16 → **1024 tokens/image**, 2 non-causal mixer layers @width 256, `<\|image\|>` span in the causal stream; training seq 4096 (image = 25% of window) | Images as first-class stream positions, no frozen external encoder | **INTEGRATED seam + measured count; smoke RUN, learning gate FAILED at 2000-step budget**: encoder 1,989,376 params by instantiation (`NATIVE-MULTIMODAL.md:152-164`); existing projector seam refuses `pack_docs>1` and keystore (`NATIVE-MULTIMODAL.md:58-63`) so vision is a **separate run shape**, off in text P4 base (`NEXT-MODEL-ARCH-v2.md:33`). 2000-step smoke exact_val **0.0 both arms B/A** (encoder grads >0, seam tested) vs gate B ≥80% — failed; checkpoint-init/longer/curriculum lever required before pretrain inclusion; 1024 tok/img kept (`runs/vision-smoke/results.json:103-104,196-197`; `NATIVE-MULTIMODAL.md:442-460`; v3.1 2026-12-12) | +1,989,376 (`NATIVE-MULTIMODAL.md:395`) | ~3.1 GMAC/image ≈ 1.5% of its 1024-token main-stack prefill (`NATIVE-MULTIMODAL.md:166-170`); seq4096 vs 2048 ≈ +6% FLOPs/token (`:233-240`, DECISION estimate) | KDA decay (½-life ~38 tok at init) attenuates early image rows — mixer+GQA KV are the compensating paths, measured only by the pending smoke's row-quartile diagnostic (`:204-207,463-464`); encoder ternary-vs-int4 delta unmeasured (`:602-605`) |
| 9 | MTP heads: auxiliary multi-token prediction heads (D=1 extra token, DeepSeek form), **train-time only, dropped at export** | Densify training signal; zero inference cost if dropped | **REFUTED at 17.8M local scale, PENDING retest at 191M**: shared head +0.40–0.62 BPB worse, separate heads neutral (+0.0064) but step +137% time, t+2 acceptance 2.87–10.84% vs 40% threshold (`MTP-DEAD.md` table). Literature **ADOPT** (13B +12%/+17% code, DeepSeek-V3 85–90% acceptance `FRONTIER-IDEAS.md:81-106`) — unreconciled at our scale; enters only behind flag with its own A/B |
| 10 | Super-adaptive budget: λ **external fixed per batch** (never learned), budget-conditioned training (λ ~ LogUniform(λ_target/4, λ_target·4), 16-bucket budget embedding), shared trunk + per-subsystem router heads (S1 loops, S2 sparse ←OFF, S3 tape, S4 store probes, S5 JEPA drafts, S6 patch pruning), hard per-token cap `B_cap` with priority order | One checkpoint serves many compute budgets; routers propose, cap disposes | **DESIGN only, PENDING proto verdict** (`SUPERADAPTIVE.md` header: "no claim below says adaptivity works"; adaptive-loop proto exists, `ADAPTIVE-LOOP.md` absent → no results claimable). Precedents measured against it: learned aux weights collapse to floor (+0.028 BPB `SUPERADAPTIVE.md` §0 via `SELFHPARAMS-REFUTED.md:21,26-29`); 1-expert router grad exactly 0 (`ROUTER-INERT.md:12-32`). Dominance criterion pre-registered (§3 of that design): ADAPTIVE must beat FIXED at matched measured cost at ≥1 low-budget point (≤1.0·B0) by ≥0.010 BPB, 3 seeds | Routers +103,052 @191M (0.052%), +136,334 @350M (`SUPERADAPTIVE.md` §5 arithmetic) | Router FLOPs ≈0.20 MFLOP/token (0.05% of B0); mean spend bounded by `B_cap` ≈ 2.26×B0 @191M (DECISION formula, §5 of design) | Collapse-to-cheapest before utility forms (absorbing state) — the design's own top risk; low-budget dominance test is the arbiter |
| 11 | Posttrain: full-body SFT (`trainable="all"`) + oracle synthetic, then RLVR/GRPO on verifiable rewards | Capability elicitation without architecture change | SFT **PROVEN**: checkpoint `runs/sft_posttrain_fix3/ckpt.pt` 3/3 resolved pass@1 1.0 on csv/json/sort (`NEXT-MODEL-ARCH-v2.md:34`); frozen-slice variant measured unable to learn format (17.7M/193M trainable). RLVR **PENDING test**: literature largest small-model lever (MATH 51.7% @7B DeepSeekMath `FRONTIER-IDEAS.md:315-337`); cheapest decisive test (GRPO ~200 steps + post-export delta) proposed, not run; ternary-retention-through-export must be measured, not assumed (`FRONTIER-IDEAS.md:328-331`) | 0 | RLVR rollouts est. 5–20× SFT FLOPs on same prompts (est. `FRONTIER-IDEAS.md:333-334`) | RL gains lost in ternary export; rollout cost on 1 GPU |

Row 1–2 sizing note (4M inference scope, verbatim honesty):
> "4M tokens as a stream: KDA state carried across the whole stream, GQA
> layers attend a sliding window of 8,192 tokens; exact attention beyond the
> trained 4,096 RoPE distances is unverified until a needle gate passes."
> (`NATIVE-MULTIMODAL.md:26-31`) — and exact-quality block selection beyond
> the window is REFUTED at current form (row 7), so the honest stream claim
> is the `INFINITE-CONTEXT.md:35-41` scoped sentence, not "4M context".

Data row (feeds all layers): BEST-DATA mix 3.83B seen tokens (web+math 72% /
code 18% / chat 6% / agent 4%), agent gated by MinHash-effective pool
(keep 18.9% sort / 3.0% edit of submitted tokens `BEST-DATA.md:209,257-267`),
staging on `/mnt` (349GB free) not `/home` (28GB) (`BEST-DATA.md:18-24`).
Chinchilla at 199.7M ≈ 3.99B; 3.83B = 0.96× — DECISION, unique-supply bound
(`NEXT-MODEL-ARCH-v2.md:32,285-287`). Status: **DECISION with measured
constraints**; corpus build gates G1–G9 in `NEXT-MODEL-DATA.md` §5.

## 2. Param + byte budget (two sizes)

### 2a. 191M-class (base = arch-v2 §6 sum, adjusted)

Base: **199,508,740** = vocab-65536 dense-MoE 12L/d768 (195,545,596) +
patch encoder 1,989,376 + tape 1,772,544 +
keystore 197,378 + loop misc 3,846 (`NEXT-MODEL-ARCH-v2.md:273-276`; faithful JEPA 106,753 **removed v3.1 2026-12-12**, weight 0 — 199,615,493 − 106,753).
Adjustments for decisions in this spec: + super-adaptive routers 103,052
(`SUPERADAPTIVE.md` §5) = **199,611,792**. MTP dropped at export → 0 export
params (train-time only, est. +3–5% train params if DeepSeek-style D=1 block,
`FRONTIER-IDEAS.md:102-103` — estimate, not measured locally). TSCT stays OFF
(already not in sum). If the 64k final-mix gate fails, subtract 4,193,024
(`NEXT-MODEL-ARCH-v2.md:38-39`).

- Export @2.17 bits/param (estimate; P2 export audit measures the real
  average `NEXT-MODEL-ARCH-v2.md:69-70`): 199,611,792 × 2.17/8 ≈ **54.1 MB**.
- Chinchilla: 20 × 199,611,792 ≈ **3.99B** tokens (budget stays 3.83B, §1 data row).
- Inference VRAM batch 1, text-only (arithmetic from measured shapes:
  bf16 runtime weights 199.7M×2B ≈ 0.40 GB `NATIVE-MULTIMODAL.md:287-294`;
  KDA state 8 layers × 196,608 B = 1.5 MiB; GQA KV 2048 B/token):
  - trained 4096 window: 0.40 GB + 8 MiB KV + 1.5 MiB ≈ **0.41 GB**.
  - with 8192 window + selected-block workspace (m=128×64×2048 B = 16 MiB):
    ≈ **0.43–0.44 GB** (matches `INFINITE-CONTEXT.md:141-146` ≈0.44 GB).
    Full-KV 4M would be 8.19 GB KV alone (`NATIVE-MULTIMODAL.md:279-280`) —
    fits batch 1 in 16 GB but decode-bandwidth-bound; not the design.

### 2b. Scaling size — DECISION (no ladder file exists)

`research/SCALING-LADDER.md` is **absent** (verified this session). DECISION
shape (from `SUPERADAPTIVE.md` §5 ASSUMED rollup, adopted here explicitly):
**16 layers, d=1024, d_ffn=4096, 6 GQA layers, vocab 65,536, embed rank 128,
same subsystem set.** Total ASSUMED **350,000,000** + routers 136,334 =
**350,136,334**. This is a placeholder target, not a built-model count; the
P8 built-params-exact gate (`NEXT-MODEL-GATES.md:50`) decides the real number
at P2. Replace wholesale when a ladder lands.

- Export @2.17 bits: 350,136,334 × 2.17/8 ≈ **95.0 MB**.
- Chinchilla ≈ **7.00B** tokens (20 × 350.14M) — note owned-assets ceiling
  ≈3.57B seen without external streams (`TOKENIZER-64K-DECISION.md:224-230`),
  so 350M at Chinchilla needs the full BEST-DATA external build.
- Inference VRAM batch 1 (arithmetic, DECISION shape; KV/token = 6 GQA
  layers × 512 B = 3072 B; KDA state 10 layers × 16 heads × 64×64×4 B):
  bf16 weights ≈ 0.70 GB; trained 4096 window KV 12 MiB + KDA 2.5 MiB →
  ≈ **0.72 GB**; 8192 window (24 MiB) + m=128 workspace (24 MiB) → ≈ **0.75 GB**.

Export MB is an estimate at the quoted 2.17 bits/param average in both
sizes; the trainer-journalled formula (factors 2 bits, factored embed 4 bits
policy, ×1.03 scales `RANK-CHOICE.md:91-97`) is the P2 audit, not this table.

## 3. Interaction matrix

| Pair | Conflict mechanism | Governing rule / watchdog |
|---|---|---|
| Loops × graph capture | CUDA graph needs fixed shapes; variable passes/sampling break capture; probe-verified flat pass curve in current code (`LOOP-GRAPH-AUDIT.md` via `NEXT-MODEL-ARCH-v2.md:200-211`) | `cuda_graph=false` is primary in P4 (`NEXT-MODEL-ARCH-v2.md:31,164`); graph = ablation arm only. W4 pass-curve watchdog (`NEXT-MODEL-GATES.md:84`) |
| Loops × JEPA | Faithful JEPA currently **refuses loops/stores** (`step_jepa2.py:127-154` via `NEXT-MODEL-ARCH-v2.md:299-303`); shares backbone passes with loop passes → double-counted passes if wired naively | P2 wiring precondition: JEPA passes and loop passes are distinct, journalled counts; W3+W4 both armed; JEPA joins default only if v2 gate passes (`NEXT-MODEL-ARCH-v2.md:293-295`) |
| IVF × causality | Index built from future cells leaks future into reads (audit HIGH2 class) | Closed in code: `read_all` processes cells in fixed blocks of 256 with per-block causal masking (`keystore.py:35-38,729-743` via `NEXT-MODEL-ARCH-v2.md:29`); block enters index only when its last token processed (`INFINITE-CONTEXT.md:99-107`) + leakage unit assert is P0 work there |
| Tape cells × seq len | Content mode: positions past last cell clamp into cell `cells-1` (measured confound at 64 cells `TAPE-REVERSE.md:227-233`) | Validator **refuses** `tape_cells < seq_len` in content mode (`config_validate.py:187-190` via `NEXT-MODEL-ARCH-v2.md:28`); W5 tape-read-share watchdog |
| JEPA segments × packing | Segment = supervised-mask run; packed windows conflate two examples' runs into one segment; turn-pooling measured contentless (consecutive cosdist 0.0044 after training `JEPA-INTEGRATION.md:346-367`) | `pack_docs=1` stated in P4 config discipline (`NEXT-MODEL-DATA.md` G7 `:363-368`); segment boundaries at doc end; faithful form uses step segments, not mask runs. Openspec `step-jepa-segments` (tool_call blocks) is the closed bolt-on's proposal — do not resurrect without new segmentation evidence (`JEPA-INTEGRATION.md:377-381`) |
| Multimodal tokens × GQA window | 1024 patch tokens = 25% of 4096 window; KDA decay attenuates early patches; GQA RoPE sees raster distance, not 2D geometry (encoder row/col embeddings carry geometry `NATIVE-MULTIMODAL.md:197-207`) | Separate run shape (vision refuses `pack_docs>1`/keystore `NATIVE-MULTIMODAL.md:58-63`); smoke row-quartile diagnostic is the gate (`:463-464`); JEPA+tape OFF in multimodal v1 (`:511-523`) |
| Adaptive routers × each other (shared budget) | S1/S2 dominate FLOP spend; S3/S4/S5 are ~1000× cheaper in FLOP-eq so a pure λ price never funds/starves them on cost (`SUPERADAPTIVE.md` §1 honesty point); all routers can saturate simultaneously | λ external fixed per batch, never learned (learned-λ collapse measured, §1 row 10); hard cap `B_cap` in priority order — base forward, tape, store ≤16 probes, loop passes ascending, JEPA drafts, sparse blocks descending (`SUPERADAPTIVE.md` §5); per-subsystem usage bands for cheap subsystems; W4/W5/W6 + realised-vs-conditioned deviation alarm (F2 extension) |
| Sparse blocks × RoPE extrapolation | 8192 window = 2× trained RoPE distance; selection errors compound (generated blocks indexed under wrong evidence `INFINITE-CONTEXT.md:342-349`) | OFF by default (row 7); needle gate at 4096/8192 on trained checkpoint required before any window claim (`NATIVE-MULTIMODAL.md:335-339,527-530`); fallback window 4096 (8 MiB KV, zero extrapolation) is a one-constant change |
| Quantization × encoder/RLVR | First-layer sensitivity: patch projection is this stack's block-0 analogue (48% of 2-bit damage sat in block 0, repaired by int4 `NATIVE-MULTIMODAL.md:496-505`); RL gains may not survive ternary export (`FRONTIER-IDEAS.md:328-331`) | Patch proj/out proj at int4, mixer ternary (DECISION `NATIVE-MULTIMODAL.md:503-504`); explicit quant application + export bit-audit counts encoder params or it silently ships bf16 (`:504-509`); RLVR gate includes post-export delta |
| Vocab 64k × corpus build | Retrain changes tokenizer sha; corpus encoded under wrong vocab = silent mismatch | Final-mix gate before any corpus is encoded (`TOKENIZER-64K-DECISION.md:193-203`); G1/G6 sha+vocab gates (`NEXT-MODEL-DATA.md:338-362`); P6/P7/P8 pre-launch (`NEXT-MODEL-GATES.md:48-50`) |

## 4. Build order with gates

Rule (from `NEXT-MODEL-GATES.md:141-143` L7 + `NEXT-MODEL-ARCH-v2.md:180-182`):
nothing enters P4 default-on without its P1/P3 evidence, **except** an explicit
bounded bet with watchdog and pre-registered flip — JEPA weight 0.1 is the
template (`W3` alarms, flip to 0 on measured harm). Blockers waived only with
the mechanism OFF in the launch config.

| Phase | Entry → Exit criteria (gate refs) | Rows activating |
|---|---|---|
| **P0 research** | Exit: every PENDING below has a named owner file + pre-stated gate: DEQ (`LOOP-DEQ.md:110-126` gates), JEPA v2 fix (B depth6 ≥0.70-class gate `JEPA-FAITHFUL.md:106,170-181`), tape in-model A/B (`NEXT-MODEL-ARCH-v2.md:188`), GQA sharpness on new ckpt (row 7 gate), tokenizer final-mix ≥10.0% (`TOKENIZER-64K-DECISION.md:193-203`), rank 3-seed tie band <0.01 BPB (`RANK-CHOICE.md:110-118`), adaptive-loop verdict (`ADAPTIVE-LOOP.md` when it lands), IVF GPU wall (`PYRAMID-IVF.md:65-70`), multimodal OCR smoke (`NATIVE-MULTIMODAL.md:434-464`: B ≥80%, A ≤2%, shuffled ≤5%). Corpus: BEST-DATA build on `/mnt`, gates G1–G9 (`NEXT-MODEL-DATA.md:332-376`), agent pool gate `seen = min(153.2M, 4×effective-unique)` (`BEST-DATA.md:257-267`) | none (evidence only) |
| **P1 prototypes** | Entry: P0 gates stated. Exit per mechanism: §4 five-gate protocol gates 1–4 (`NEXT-MODEL-GATES.md:99-119`): parser round-trip, counter fires, ablation changes output, 3-seed effect with CI excluding 0 (BPB claims ≥0.005; non-inferiority `delta ≤ +0.01`). Specific: DEQ proto PASS-depth-eq/params lines; JEPA v2 proto gate; tape in-model A/B at equal tokens + zero-read moves output; MTP A/B at 191M scale (separate-heads arm only, acceptance ≥40% or drop); super-adaptive proto dominance at proto scale (`SUPERADAPTIVE.md` §3 rule); multimodal smoke B/A/shuffled gates | rows 3,5,9,10 prototypes; row 8 smoke |
| **P2 integration (behind flags)** | Entry: P1 exit for that mechanism. Exit: wires + counters armed + refusal tests, incl.: JEPA faithful wiring into `DormouseModel`/trainer with W3 counters from step 0 (`NEXT-MODEL-ARCH-v2.md:299-303`); production loop `h+x` injection verification or code change (`:24`); block-0 int4 FFN bug fix (`RANK-CHOICE.md:39-44`); TSCT threading through MoE **only if** 3-seed dense arm adopted (`RANK-CHOICE.md:120-124`); multimodal insertion at marker span + explicit encoder quantization (`NATIVE-MULTIMODAL.md:532-550`); `tape_read` counter armed in `wiring.py` (debt 1, `NEXT-MODEL-GATES.md:180`); export bit-audit at real average bits | rows 1 (bug fix), 3,4,5,6,8 behind flags, all default-off except JEPA bet |
| **P3 smoke gates** | Entry: P2 exit. Exit = L1–L9 launch record (`NEXT-MODEL-GATES.md:121-160`): P1 clean tree/preflight, P2 parser round-trip every field, P3 built-object echo honours names (1-expert MoE named `ffn2`), P4 counters firing steps 0–2 per-mechanism table (`:60-69`), P5 per-pass loss applied (`pass_loss>0`) if depth claimed, P6 markers 1-token, P7 tokenizer sha == manifest, P8 vocab + built-params exact, P9 warm-start allowlist, P10 200-step smoke in pre-registered band with `bpb_gate` invoked by wrapper (exit code saved). Plus IVF GPU-wall measurement at production p (blocker, `NEXT-MODEL-ARCH-v2.md:192`) | rows 1,2,2b,6 verified; 3,4,5 armed per P1 verdicts |
| **P4 pretrain** | Entry: L1–L9 all green **or** blocker explicitly waived with mechanism OFF (`NEXT-MODEL-ARCH-v2.md:180-182`). Default-on set: rows 1, 2, 2b (if gate green), 6 (flag on, p=16), JEPA 0.1 bounded bet (flip rule in launch journal), loops at **trained P=3 only if** P1 DEQ/form gate passes — else loops OFF (P=1) and the run is the clean comparison (`NEXT-MODEL-DATA.md:233-249`). Tape content arm on only if in-model test green, else shift-control or off. MTP only if P1 191M A/B passes. Sparse OFF (row 7). Vision OFF (separate run). In-run: W1 live-vs-avg (alarm >0.05, abort >0.20 BPB), W2 base gate, W3 JEPA, W4 pass curve, W5 tape read-share, W6 counter-delta abort, W7 divergence; C1 reload-and-rescore every save, promotion by reload score never journal (`NEXT-MODEL-GATES.md:151-163`) | rows 1,2,2b,6 + gated 3,4,5,9; 7,8,10 OFF |
| **P5 posttrain** | Entry: P4 checkpoint promoted by C1 reload score (`NEXT-MODEL-GATES.md:151-160`). Full-body SFT recipe inherits unchanged (fix3 lesson `NEXT-MODEL-ARCH-v2.md:34`). RLVR enters only after its ≤1 GPU-h decisive test measures reward lift **and** post-ternary-export delta (`FRONTIER-IDEAS.md:336-337`); super-adaptive serving (row 10) enters only after proto dominance + P3-style smoke on the P4 checkpoint with realised-cost journal rows | row 11; row 10 serving if gated |

Openspec mapping (the four proposals are P2 scopes, not decisions):
`loop-input-injection` → row 3 wiring (its "verdict pending" text is
superseded by `LOOP-INJECT.md` iters 3–4); `tape-content-read` → row 4
(rejected as length fix by `TAPE-REVERSE.md:438-449`, kept as in-model A/B);
`pyramid-ivf` → row 6 (wiring was its "NOT built" item; block-causal fix is
now in code per row 6); `step-jepa-segments` → row 5 closed bolt-on — its
per-tool-call segmentation idea survives only as the faithful form's step
definition, gated by JEPA v2.

## 5. Thesis

Each part of this stack exists elsewhere: recurrent-depth sharing (Huginn/
LoopLM/MoR), latent step prediction (StepJEPA), content-addressed tape,
IVF episodic stores, block-sparse attention (MoBA/NSA), native patch
multimodality, MTP aux heads, budget-conditioned adaptive compute, RLVR.
None of the measured failures above refute the parts — they refute specific
forms at specific scales (depth generalization for token loops, JEPA
predictor precision at slot-64, GQA block selection on a diffuse checkpoint,
tape as a length extrapolator). The invention claimed here is the
**combination under simultaneous constraints**: ~200M params exporting at
~54 MB ternary, training and serving on one 16 GB GPU, an unbounded-length
stream whose state is O(1) in VRAM (KDA carry + 8 MiB–16 MiB window KV),
images and tool calls in the same causal token stream, and every adaptive
mechanism priced against one external λ with a hard cap — where each
unproven part is either OFF, behind a flag with a named gate, or present
only as a weight-0.1 bounded bet under a watchdog with a pre-registered
flip. That discipline — gates, not hopes, deciding what ships — plus the
measured compression (2.17 bits/param) and the O(1)-state stream, is why
the sum is a claim no single part makes alone.

Honest external sentence (only if P4/P5 gates pass as written):
> "A ~200M-parameter model exporting to ~54 MB that processes unbounded-length
> streams at constant VRAM, reads images natively in-stream, and matches its
> fixed-compute baseline at every measured cost point — with exact attention
> guaranteed only inside its trained 4,096-token window."

Until P4/P5 pass, the only honest external sentence is the scoped stream
claim in §1 row 7's note (`INFINITE-CONTEXT.md:35-41`).

## Appendix: measured-number index (no number without a source above)

- Params: 199,508,740 base, JEPA removed v3.1 (`NEXT-MODEL-ARCH-v2.md:273-276`), routers
  103,052/136,334 (`SUPERADAPTIVE.md` §5), encoder 1,989,376
  (`NATIVE-MULTIMODAL.md:164`), tape 1,772,544 / keystore 197,378 / loops
  3,846 (`NEXT-MODEL-ARCH-v2.md:45-48`), faithful JEPA 106,753 (`:269`).
- Export 2.17 bits/param is an estimate pending P2 audit (`:69-70`).
- VRAM figures are arithmetic from measured shapes (KV 2048 B/token,
  KDA state 1.5 MiB `NATIVE-MULTIMODAL.md:276-286`); kernel wall at
  seq 4096 unmeasured (`:239-240`).
- 350M shape is DECISION/ASSUMED (§2b); `SCALING-LADDER.md` absent.

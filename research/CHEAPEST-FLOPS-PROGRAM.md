# CHEAPEST-FLOPS-PROGRAM - one 16 GB card (RTX 5070 Ti), 650M scale

Status: DESIGN/program spec, read-only audit, no code changed, no run launched. Date: 2026-12-18. Tags: **MEASURED** (local file/journal/meta-build named here), **ESTIMATE** (arithmetic from measured inputs), **PAPER** (primary claim, not replicated here). Hardware anchors (MEASURED): RTX 5070 Ti, bf16 dense 90.5 TFLOP/s, fp4 measured 483 TFLOP/s, 729 GB/s HBM, 16 GB card (~14.9 GiB usable after runtime headroom).

## 1. Objective: the frontier, protocol, FLOP count, current point

### 1.1 Frontier definition

Minimize **active FLOPs per token** at fixed total capacity (params/VRAM) and fixed data exposure, equivalently maximize quality per FLOP. The frontier is the Pareto set of

- x-axis: `F_arch` = nominal training FLOPs/token = `6 * N_active + C_core` (no recompute,
  no hardware rate); report `F_exec` (with checkpoint recompute) separately.
- y-axis: held-out BPB at fixed token budget D, seed 7, fixed eval batch ids and
  manifest denominator (lower is better).
- family controls: `N_total` (total params / static VRAM) and `D` (tokens/bytes).

`N_active` = parameters read per token in GEMMs: all attention projections/gates, all shared FFN weights, `k` of `E` routed experts, router `d*E`, and the tied factored table counted in full (the head reads both factors; lookup itself is O(1)). Report both body-only and +embed/head conventions (as MOE3B does); they differ by 4.36M params (0.67% at 650M).

### 1.2 Fair comparison protocol

1. **Iso-params**: arms equal `N_total` within +-1% AND equal static VRAM; this isolates
   capacity. Any arm that buys quality by growing total params is not a FLOP-efficiency win
   until tested at iso-params.
2. **Iso-tokens**: same D tokens, same byte stream/order (seed 7), same LR schedule shape
   (WSD fraction), same warmup; LR must be calibrated per shape or held identical and flagged
   (current 5e-6 is a smoke fit-probe value, not a tuned LR, MEASURED config comment).
3. **Iso-FLOPs**: equal `F_arch * D` within +-1% including `C_core`; this is the adoption
   comparison for architecture. Steps scale inversely with `F_arch`.
4. **Iso-wall**: measured s/step and tok/s at the launch geometry (8192 tok/step); wall is a
   hardware/engine readout, never substituted for FLOPs (report both).
5. **Eval contract**: held-out BPB uses manifest `bytes_per_token` and token count, not a
   config guess; `eval_batches` >=16; report batch count and denominator with every BPB;
   0.000 without explicit empty is an error; single-seed runs are screening only, any claim
   >=0.02 BPB needs 2 seeds or a measured noise floor.
6. **Adoption threshold (pre-registered currency)**: at iso-FLOPs (or iso-tokens when
   FLOPs equal), adopt iff delta BPB <= -0.02; recommend iff <= -0.005; reject if > +0.005
   with counters/verifier clean. For a pure FLOP cut (MoE) adopt iff MoE <= dense +0.01 at
   iso-FLOPs (confirmed if <= dense -0.05), reject if > dense +0.03 with liveness passing
   (MOE3B/RESEARCH50-moe-revolution gate).

### 1.3 How to count FLOPs (KDA / conv / GQA / MoE / recompute)

- **Linear GEMMs**: 6 * N_active (forward 2N + backward 4N), counted at dense FLOP rates
  regardless of ternary/fp4 storage (QAT shadow training arithmetic is dense, PAPER
  RESEARCH50-chinchilla-ternary §2: training FLOPs stay ~6ND at any stored bit width).
- **GQA core** (5 of 15 layers, S=2048, d=1280): forward ~2*L_gqa*S*d per token, training
  causal ~6*L_gqa*S*d = **0.079 GFLOP/token** ESTIMATE; non-causal upper bound 12*L_gqa*S*d
  = 0.157 GFLOP/token (MOE3B convention).
- **KDA core + conv**: chunkwise delta-rule matmuls O(H*d_k^2 + H*C*d_k) per token/layer,
  plus depthwise conv 4*packed: **~0.02-0.04 GFLOP/token train over 10 layers** ESTIMATE
  (<1% of 6N). Conv weights are parameters (7,680/layer) already in N_active.
- **MoE**: router GEMM = 2*d*E per token forward (included via active `d*E` in N_active);
  expert dispatch sort/gather/pad is 0 nominal FLOPs but a wall cost (eager dispatch
  measured 1.5-2x step time at 191M, MEASURED ROUTER-INERT/MOE3B); count it as 0 FLOPs,
  report wall separately. Total expert params count in N_total (optimizer state exists for
  every trained expert), only k experts in N_active.
- **Checkpoint recompute**: every block is checkpointed (arm a counter `ckpt_blocks=60000`
  = 15 blocks x 4000 steps, MEASURED), re-running block forward inside backward. Recompute
  adds ~2N per block forward; with full-block checkpointing `F_exec ~= F_arch * (1+1/3)
  = 1.33x` (+25-33% ESTIMATE, some non-block ops not recomputed). Report F_arch for
  architecture comparisons and F_exec for wall/throughput honesty.

### 1.4 Current point (MEASURED)

Model 649,638,543 params (CPU meta-build of arm-a config): block.mlp 589,843,298 = **90.80%** of model; block.attn 55,396,781 = 8.53%; factored embed 4,358,784 = 0.67%; norms 39,680. Per block 43,062,868: MoEFFN 39,322,880 = shared SwiGLU 19,660,800 (45.66% of block) + expert SwiGLU 19,660,800 (45.66%) + router 1,280; so **FFN half = 45.7% of block, but the shipped E=1 fast path runs BOTH SwiGLUs (ffn2 = 91.3% of block, 90.8% of model)**; attention per layer KDA 3,737,428 (10 layers) or GQA 3,604,484 (5 layers).

| point | N_total | N_active | F_arch GFLOP/tok | F_exec EST | heldout BPB | wall | peak |
|---|---:|---:|---:|---:|---|---|---|
| plain P1 (arm a) | 649.6M | 649.6M | 3.90 (6N) +0.10-0.20 core = 4.00-4.10 EST | 5.3-5.5 | 3.8689@3999, 32.77M tok | 0.895 s/step = 9146 tok/s | 10.067 GiB |
| P1+AttnRes (arm a2, preliminary) | 654.9M (+5.3M) | 654.9M | +0.032 GFLOP (+0.8%) | +same | 3.8544@1749 vs 4.1583 plain@1749 (14.33M tok) | 1.10 s/step (+23%) | 9.279 GiB |

Plain effective rate on 6N = 35.7 TFLOP/s = 39.4% of bf16 dense 90.5 TF; journal `lowbit_gemm_share=0.3203` at 650M (68% non-GEMM step). AttnRes gain = -0.304 BPB at iso-token/14.33M tok, single seed, a2 reached only ~1999 steps of 4000 (preliminary).

## 2. Candidate mechanisms ranked by expected FLOP or quality-per-FLOP effect

Ranking rationale: FLOP cuts at fixed capacity first, then measured quality-per-FLOP wins at zero/near-zero FLOP cost, then shape/precision/wall enablers.

### 2.1 MoE active-fraction at 650M (biggest FLOP lever, quality unproven) - rank 1

Arithmetic (ESTIMATE from meta-count; builder supports `moe_expert_ffn` split, shared or routed-only): `N_total = 59.795M + 15*3*1280*(F_s+E*F_e) + 15*1280*E`, `W_act=F_s+k*F_e`, `N_active = 59.795M + 57600*W_act + 19200*E` (scales +~100). `C_core` unchanged (0.10-0.20 GFLOP/tok), so total cut is slightly less than 6N cut.

| shape (E,k,F_s,F_e) | N_total | N_active | 6N_act GFLOP | total w/ core EST | 6N cut |
|---|---:|---:|---:|---:|---:|
| current (1,1,5120,5120) ffn2 | 649.6M | 649.6M | 3.90 | 4.00-4.10 | 1.0x |
| E8 k2 F_s=F_e=1024 | 590.8M | 236.9M | 1.42 | 1.52-1.62 | 2.74x |
| E12 k2 F_s=F_e=1024 | 826.8M | 237.0M | 1.42 | 1.52-1.62 | 2.74x (more capacity) |
| E16 k4 F_s=1024 F_e=512 | 591.0M | 237.0M | 1.42 | 1.52-1.62 | 2.74x, C(16,4)=1820 vs C(8,2)=28 |
| E16 k2 F_s=F_e=512 | 561.5M | 148.6M | 0.89 | 1.00-1.10 | 4.37x (aggressive) |

VRAM: measured peak 10.067 GiB at 649.6M = 16.6 B/param; at 14.9 GiB usable the linear ceiling is ~0.96B total params (constant-overhead estimate ~1.2B). E12 (826.8M) projects ~12.8 GiB at 16.6 B/p and fits with ~2 GiB margin; E8/E16 shapes are below baseline mass; keep a MoE budget <=0.85-0.90B total until a timing drill measures peak. EMA off frees 2 B/p (~1.3 GB at 650M, ~160M extra experts) but needs the W1 live-vs-average gate.

Known evidence: Stage 0 liveness PASS (CPU probe 2026-12-13): router grad >0 in 15/15 layers (min 4.79e-6), dead frac 0.0, sensitivity >0.05, k>=2 forced (E=8,k=1 grad 1.05e-12 exactly inert, MEASURED MOE3B §5.1); fine-grained split implemented and meta-verified (PRIMARY-FG 2,878,317,333 total / 113,634,533 active body, tests 9/9, MEASURED workshop appendix). Local quality evidence is negative only: live 16-expert top-2 = -0.0011 BPB at 1.5-2x wall (191M, classified loss); widened dense beat 1+1 MoE by 0.4975 BPB@800; pilot config (586M total, E128 k4 F192, active 33.5M/5.7%) exists but **NOT RUN**. Papers positive (DeepSeekMoE, OLMoE 2x speed at active params, Krajewski 20x dense budget at 1e20 FLOPs, aux-free balance Wang et al.) but our pilot budget ~2.3e16-1.15e17 FLOPs is below Krajewski's fit range (>=2.95e18) (PAPER).

Spec -> invariants -> verifier -> gate chain:
- Spec: E>=8, k>=2, `moe_expert_ffn>0`; eager dropless or capacity fixed-shape (graph needs
  fixed shapes; capacity drops overflow tokens, count `dropped`); aux-free balance_bias
  step 0.001 clamped +-1; weights from bias-free scores (V3 fix optional, one variable).
- Invariants: L1 config refusal E1/k1; L2 router grad finite/nnz>0 step0+every eval;
  L3 randomising router weights maxdiff>0; L4 dead experts (<0.2x mean) <=20%, max load
  <=3x mean after 500 steps, entropy reported; L5 balance_bias norm>0, saturation <=10%;
  L6 sum(expert_hits)==moe_route==tokens*k per layer; dropped=0.
- External verifier: `verify/routing_liveness.py --selftest` with negative controls
  (E=1,k=1 and E=8,k=1 must FAIL L1/L2), analytic uniform/one-hot anchors,
  expert-permutation equivariance; JSON per-layer rows, exit 2 on gate fail.
- Gates: G-BPB MoE <= dense+0.01 at iso-FLOPs adopt (confirmed <= dense-0.05); reject if
  > dense+0.03 with liveness pass; G-LIVE all layers step0+final; G-SPEED wall overhead
  <=1.25x isoFLOP ideal (dispatch failure is separate from architecture rejection);
  G-FIT peak <=14.9 GiB; G-REASON not >2 pts worse on a reasoning spot-check (Abnar
  caution at 95%+ sparsity).
- Decisive cheap experiment: meta-build shapes (0 GPU-h), 30-step timing/liveness probe
  (0.03 GPU-h), then paired 800-step-equiv isoFLOP: dense 800 steps = 0.20 GPU-h vs E8k2
  and E16k4 ~2192 steps = 0.54 GPU-h each at 0.895 s/step worst case (less if step scales
  with active FLOPs); borderline within +-0.03 extends to 4000-equiv (dense 0.994 h, MoE
  ~2.7 h worst, ~1.5 h active-scaled). Kill: live-router MoE > dense+0.03 BPB at
  4000-equiv closes MoE at this scale/ternary regime; liveness failure = fix instrument
  and rerun, not a verdict. Elastic top-k only after fixed-k passes (matched mean-k).

### 2.2 Replace ffn2 with one wide SwiGLU d_ffn=10240 (config-only, FLOP-neutral) - rank 2

Arithmetic: current MLP per block = two SwiGLUs d_ffn=5120 (2 x 19,660,800 + 1,280 router); set `moe_experts=0, d_ffn=10240` -> single SwiGLU 3*1280*10240 = 39,321,600 per block. N_total = 649,619,245 approx (-19,298 params incl router+scales, -0.003%), F_arch unchanged (+0.00 GFLOP/token), router/dispatch deleted. Same function cost, one nonlinearity instead of two parallel FFN reads. Evidence: MEASURED meta-build (90.8% of model in mlp, 2 equal SwiGLUs; ROUTER-INERT §2: 191M blocks.mlp 88.8% = shared 84.9M + routed 84.9M, "no arm disables one at fixed tokens/ steps"); MEASURED MOE-VS-DELTA arm A vs B at 191M/800 steps: MoE 1+1 (2x SwiGLU 3072) BPB 3.6053 vs dense single wide 6144 BPB 3.1078 = **-0.4975 BPB at equal params** (wall 273 s vs 258 s, seed 7, 800 steps, old lr 6.25e-5). Spec -> invariants -> verifier -> gate: config-only (`moe_experts=0`, `d_ffn=10240`); invariants param count 649,619,245 +-0.1% and 6N 3.8976 GFLOP/token +-0.1%, no router/balance buffers/counters, eval manifest fixed; external meta-build/FLOP checker; gate adopt iff delta BPB <= -0.02 at iso-FLOPs 4000 steps (or <= +0.005 if neutral and simpler; no FLOP saving), reject if > +0.005. Decisive experiment: one 4000-step run 0.994 GPU-h (arm a already is the control), optionally 800-step 0.20 GPU-h screen. Kill: BPB worse by > +0.005 at iso-FLOPs -> keep ffn2. Note: 2.1 MoE and 2.2 are alternatives for the FFN slot; test both, do not stack blindly (MoE with `shared=0` gives a clean single-FFN baseline too).

### 2.3 AttnRes (P1+AttnRes, no loop): measured pending Phase 0 - rank 3

Arithmetic: +5.3M params = +0.82% N_active = +0.032 GFLOP/token; depth-mix math is O(d) per site (negligible FLOPs), but measured wall +23% (1.10 vs 0.895 s/step) means kernel/launch overhead exceeds param ratio; peak 9.279 GiB in a2 journal. Evidence: MEASURED arm a2 3.8544@1749 vs plain 4.1583@1749 (-0.304 BPB at 14.33M tokens, same budget/seed, single seed, a2 stopped ~step 2000 of 4000) vs plain at 3999 3.8689; Kimi PAPER 48B/1.4T (arXiv:2603.15031). Note plain eval at 1749 was a transient (plain 4.05@1249, 4.16@1749, 4.20@1999, 3.87@3999), so single-arm comparison at 1749 is not a converged delta. Spec -> invariants -> verifier -> gate: keep everything else arm-a identical, `attnres=true`, loop_passes=1; invariants: attnres_msg/gamma counters fire, init density mix identity, QAT-exclusion audit (no attnres/loop param ternarized); external numpy mixer oracle maxabs <1e-5 (`verify/loop_prelude_check.py` item 1/6); gate adopt iff BPB <= plain -0.02 at iso-FLOPs (adjust steps for +0.8% F_arch) on completed 4000-step run and 2nd seed; drop if worse by >0.02. Decisive experiment: complete a2 to 4000 steps (remaining ~2001 steps x 1.10 s = 0.61 GPU-h; rerun from snapshot if checkpoint was purged) + seed-8 pair A/A2 (~2.2 GPU-h total). Kill: no win at 3999 or negative at 2 seeds -> drop AttnRes, and loop arms' AttnRes component is confounded (run A' loop-free without AttnRes only if needed).

### 2.4 Loop P2/P3 + FERN anchor (Phase 0 running, pending) - rank 4

Arithmetic (ESTIMATE, spec vs actual configs disagree, flag): LOOP-PRELUDE partition 4 prelude / 8 loop / 3 coda gives applications/token 23 (P2, +53.3% F_arch) and 31 (P3, +106.7%); configs b/c/d put coda inside each pass ("11 loop+coda per pass"): B 26 apps (+73.3%), C/D 37 apps (+146.7%), isoFLOP step budgets 2307 / 1621 steps @8192 = 491.5M layer-apps. Recompute AttnRes/gate adds +5.2M params (+0.8%) to all loop arms. Loops increase GFLOP/token; they are admissible only if isoFLOP BPB gain >=0.02 (must beat a 1.5-2.5x-tokens-larger plain arm at equal FLOPs). Evidence: all local loop lines failed (LOOP-H G1 +0.0358 >0.02; FERN anchor G1 +0.0283; production loop lost to DEEP by +0.188/+0.372 BPB at iso-applications; priced exits collapsed exit@1=100% at 300 steps); PAPER Inkling 1.51-1.91x compute-equivalent ladder; GLM from pretrained admission. Phase 0 arms b/c/d launched 2026-12-16 05:09 and exited code 1 within 10-24 s with `CUDA_ERROR_OUT_OF_MEMORY from cuGraphInstantiateWithFlags` (configs line 67 `cuda_graph=true` despite header comment saying false; arm a/a2 ran with graph replay 4000). Re-run is in progress; graph memory must be fixed or graph off. Spec -> invariants -> verifier -> gate: prelude feeds every pass, KDA state reset per pass (scan_carry=0), loop_scan=false, gated message gamma=tanh(Gz) with G=0 init (gamma=0 exactly at init), per-pass CE weights [0.5]*(P-1)+[1.0], AttnRes blocks; invariants: loop_fwd = steps*(P-1), per-pass CE counters >0 and strictly decreasing, mean|gamma|>0.01, init-identity bitwise vs P1 twin; external `verify/loop_prelude_check.py` (numpy mixer/gate oracle <1e-5, init identity, message-blocked identity, counters audit, pass-curve R 1..32, QAT exclusion); gates G-pay B,C <= A-0.02 at isoFLOP, G-flat bits(R32)-bits(R3) <= +0.02, G-supervision CE1>CE2>CE3, G-gate, G-anchor adopt iff BPB(D)<=BPB(C)-0.005, kill B and C both fail G-pay or flatness fails. Decisive cheap experiment: finish Phase 0 (~2-3 GPU-h remaining for b/c/d + a2 completion 0.61 h). Kill per pre-registered gates; no retune.

### 2.5 Vocab 64k (measured fertility multiplier, small FLOP cost) - rank 5

Arithmetic: factored table `128*(V+d)`: V=32773 -> 4,358,784 params; V=65536 -> 8,552,448 (+4,193,664 = +0.65% N, head 6N +0.025 GFLOP = +0.64% F_arch; head reads both factors). At fixed byte coverage, BPB/FLOP per byte falls by token reduction: MEASURED EFFICIENCY-BUDGET: -11.25% tokens vs 32k on final-mix heldout (gate >=10% pass: 5,463,135 vs 6,155,388 tokens on 22.3 MB), decomposition pure-vocab -4.91% (x1.052), corpus-match -6.66%; hard15 -11.01%. Net byte-compute multiplier x1.052-1.127 for +0.64% per-token FLOPs. Blocker: config validator accepts only vocab {32768, 32773, 257} (`config_validate.py:406-412`), vocab-65536 refused (MEASURED FIRST-MODEL-RECIPE P8); first-model 64k meta-build 612,208,334 params for C600 shape; tokenizer64k exists, local 319.8M tokens re-encode at measured 152k tok/s single stream = ~0.58 h (sharded faster). Spec -> invariants -> verifier -> gate: extend validator allowed-vocab set + declared-params pin; external tokenizer round-trip/fertility script on fixed manifest bytes (external anchor: token count + bytes/token recorded); gate >=10% fewer tokens on the exact heldout manifest at delta BPB per byte <= +0.01 (or iso-FLOPs BPB <= -0.02), kill if <10% or BPB worse. Decisive cheap experiment: re-tokenize fixed byte sample, then one paired 650M run (800-2000 steps, 0.2-0.5 GPU-h) vs arm a. Note fertility != BPB quality; no claim without paired BPB.

### 2.6 KDA:GQA ratio and attention placement - rank 6 (small ceiling)

Arithmetic: attention = 55.4M params (8.53% of N) split 10 KDA (3.737M/layer) + 5 GQA (3.604M/layer, 2:1 ratio, pattern kda,kda,gqa x5). GQA linear share 18.0M = 2.77% N (0.108 GFLOP/token); GQA core 0.079 GFLOP causal (0.157 non-causal). Removing all GQA saves <=~4.6% F_arch (0.19 of 4.1); KDA core+conv ~0.02-0.04. Changing ratio/placement is a <=5-10% lever. Evidence: 2:1 is shipped/adopted (BEST-ARCHITECTURE; BEST-CONFIG old "gqa_every=2 faster and better @2000"); GQA-SHARP sparse block gate 0/4 layers pass, oracle fails 3/4; LSA CLOSED mass 0.838; CSA/HCA plug-in relerr 0.69-0.92 vs <=0.05 gate; KDA state 192 KiB/layer, 0.39 bit/token/layer, recall ceiling ~64 pairs/head (PAPER/local TTT-LINEAR); FRONTIER_10_SPEC proposes 3:1 KDA:global DESIGN only. Spec -> invariants -> verifier -> gate: config pattern/ratio; invariants kda_fwd/gqa_fwd counters = layers*steps, scan/state checks, exact recall probe on heldout; external recall verifier + param/FLOP checker; gate adopt iff delta BPB <= -0.02 at isoFLOP OR saves >=5% F_arch with delta BPB <= +0.005 AND needle/long-context probe not worse; kill if BPB > +0.02 or recall fails. Decisive experiment: 3:1 (or 4:1) vs 2:1 at 650M 1500-4000 steps (0.4-1.0 GPU-h/arm, ~2 GPU-h); low priority, run only after 2.1-2.5.

### 2.7 Width/depth and FFN/attention rebalance at fixed FLOPs - rank 7

Current shape is extreme: FFN 90.8% / attn 8.5%. At fixed N_total, 6N is unchanged, so this is a quality-per-FLOP optimization only. Evidence: STABLE-SCALE (MEASURED/ESTIMATE) width sweep gate designed but NOT RUN: init has no fan-in rule, final/emb variance grows with width (d768 final/emb 5.67, delta ~linear in width; KDA-pattern delta 2.8x GQA at d256), no muP LR transfer (optimal Adam lr ~1/width; current fixed lr); required init std=0.02*sqrt(768/fan_in), LR x(768/d) per group, router init 1/sqrt(d). Old depth results: DEPTH-FINAL small-scale 10 arms, passes dead (P1 98% vs P4 82.5%, cosine >0.98); VIRTUAL-DEPTH 1 block x8 0.7656 vs 8 blocks x1 0.6693 (-0.096 BPB real depth, 4.5x file); BEST-CONFIG 3x768x6 2.695 BPB 35.8k tok/s vs 3x1536x6 2.690 14.5k vs 3x2048x6 2.739 12.3k (wider raises GEMM share/MFU 30.6%/21.7% -> 37.8%/31.6% -> 41.4%/43.6% but not time-to-quality at 100M-class). Also 0-FLOP candidates from papers/design: LNS 1/sqrt(l) on pre-norm outputs (FRONTIER_10_SPEC: paired 200M dBPB -0.0163, DESIGN/paper, unverified locally), gaussian ternary threshold (2.8 below). Spec -> invariants -> verifier -> gate: fix init fan-in + per-group LR table first; invariants delta RMS flat across widths (d2048/d768 in [0.8,1.25]), parameter counts equal within 1%, LR slope fitted; external meta-build/FLOP checker and width-sweep fit; gate adopt best cell iff delta BPB <= -0.02 at isoFLOP (4000 steps per cell); kill if no cell wins. Decisive experiment: STABLE-SCALE width sweep 4 widths x 4 LR x 1500 steps = 16 cells ~4-6 GPU-h (smaller widths faster), then confirm best cell vs baseline 4000 steps (~2 GPU-h). Requires small code change (init/LR rules), so lower priority than config-only.

### 2.8 Lowbit / fp4 precision spread (FLOP-neutral, wall + quality risk) - rank 8

Arithmetic: nominal FLOPs unchanged (6N); precision changes hardware rate only (fp4 measured 483 TF vs bf16 dense 90.5 TF, MEASURED; backward bf16 81 TF). Evidence: LOWBIT-FP4 3L d1536 6 passes: bf16 12,387 tok/s BPB 2.7108 vs nvfp4 14,400 (+16.3%) BPB 2.7826 (+0.068, 1000 steps single seed); forward GEMM 483-537 TF vs 89.3 peak, but backward holds 39.9 of 47.1 GEMM ms; whole-step ceiling 1.19x; transition zero gain at d~490, +1.1% d512, +6.7% d768, +12.2% d1536. FP4-BACKWARD: fwd+bwd fp4 +9-10% (17,734 -> ~19,300-20,000 tok/s), BPB off 2.8121 / both 2.6779 (noise, 500-600 steps); bf16 values below fp4 scale floor -> exact power-of-two shift needed (silent 0.0 otherwise); dx-fp4 under CUDA graph segfaults in cuGraphLaunch (needs grad ckpt, >=3584 tok/step; refusal in config_validate/graph), dw-only 2000-step arm was slower (13,873 vs 15,342 tok/s) and failed literal |dEval|<=0.02 quality gate (better direction, contaminated pair, no cliff). NVFP4-WAS-WRONG: activation E2M1 row quantizer 11.49% rel L2 on a projection; diverging checkpoint CE 6.7651 vs CPU 10.1807 (3.4157 nat), healthy checkpoints absorb 0.0012-0.022 nat; eval must be autocast-off; lowbit default off in production (except shipped 650M `lowbit_mode=nvfp4` read; arm a counters lowbit_calls=1,408,000, fp4_act_store=0, backward dx/dw dense 704,000 each). Ternary: TERNARY-COST published tax +0.23-0.33 nats = 0.35-0.48 BPB at 99-600M/100-300B tokens, parity only >=1.3B/100B (BitNet PAPER); our 1.2B tokens vs 30B QAT requirement, best estimate ~0.5 BPB cost at 138M; gaussian threshold (0.612 sigma) measured +1.4-1.5 dB SQNR unit-scale (6.45 vs 5.03 dB MSE-optimal ternary vs absmean, Lloyd 6.53; LEARN scale is ours, BitNet cannot) free quality candidate; ternary-native full bundle (remove block0 dense, A8, subLN, no bias, ReLU2, native LR) projected parity >=1.3B, Stage A/B designed not run; ternary master codes-only 98.71% vs >=99% gate FAIL; int8 master 86.0% FAIL; GaLore +0.237 FAIL. Spec -> invariants -> verifier -> gate: any precision arm paired vs bf16 at same data/steps; invariants lowbit_calls/ternary_ste_bwd counters >0, read counts >0, no NaN, eval autocast off, graph replay clean; external anchor vs fp32/bf16 reference (rel err tolerance stated pre-run, no golden hash of own run); gate adopt only if wall >=1.10x at equal BPB and
|dBPB| <= +0.02 over >=2000 steps with resolvable eval (eval_batches >=16), or memory
saving with <= +0.005 BPB; kill if quality > +0.02 or graph segfault. Decisive cheap: fp4_act_store on/off 200-step memory drill (old 21% memory saving, 0 BPB small-scale, unverified at 650M) 0.05 GPU-h; gaussian ternary unit + 2000-step paired (0.3-0.5 GPU-h); fp4-dw gate rerun 0.66 GPU-h designed (SPEED-100K). Keep precision frozen for FLOPs claims.

### 2.9 Grad-checkpoint recompute overhead (executed-FLOP lever) - rank 9

Arithmetic: arm a `ckpt_blocks=60,000` = 15 blocks x 4000 steps MEASURED -> every block forward recomputed; F_exec adds ~+33% over F_arch (range +25-33% ESTIMATE), ~5.3-5.5 vs 4.0-4.1 GFLOP/token; ckpt-off OOMs at 16,384 and is unproven at 8,192 (MEASURED RESEARCH50-kernel-fusions; 16GB card). Candidates: selective recompute (store cheap intermediates, recompute only GEMM-heavy parts), fp4 activation store (old 21% memory saving for 0 BPB, BEST-CONFIG), micro-batch/grad accumulation (same 8192 tok/step as 2x4096, lower activation peak, more launches). Wall lever, not nominal FLOPs; but executed FLOPs are what the GPU actually pays. Spec -> invariants -> verifier -> gate: counter recompute/ckpt_blocks and fwd/bwd counts; external FLOP accounting includes recompute multiplier; gate adopt if peak <=14.9 GiB at 8192 tok/step and wall >=1.10x faster or F_exec -20% at equal BPB (2000-step paired |d|<=0.02, graph replay clean); kill if OOM or <5% wall gain. Decisive experiment: ckpt-on vs off/selective/fp4-store timing+peak drill at 650M (0.2-0.5 GPU-h; 200-step timing probe first). Resolve before trusting any "FLOPs per BPB" claim.

### 2.10 Memory-for-capacity enablers and optimizer recipe (quality/FLOP enablers) - rank 10

- EMA shadow costs +2 B/p static (8 B/p as configured vs 6 B/p no-EMA, MEASURED
  SCALING-LADDER/VRAM-TIERS) = ~1.3 GB at 650M (~160M extra expert params). Old 138M
  measurement claimed -0.018 BPB from EMA (BEST-CONFIG) but STABLE-SCALE retracts EMA as a
  standing rule (sign flips between checkpoints); gate W1 live-vs-average BPB at 650M,
  adopt EMA-off only if delta BPB <= +0.005; frees memory for MoE.
- int8 EMA+EF Tier-2 adopted stack 8.01 B/p; int8 grads SR no-EF passes synthetic
  +0.000002@200; do not revive GaLore (+0.237 fail) / ternary master (98.71% fail) without
  new mechanism+spec+gate.
- Muon code-present not production (per-param Python loop ~100 s launches, not
  graph-capturable; uncalibrated LR 12-48x too small, PENDING-PROBE BEST-ARCH); requires
  LR recalibration + graph path; no FLOP change. Probe only after shape/LR calibration.
- Activation store bf16 -> fp4: 21% memory saving, 0 BPB old small-scale; memory enabler
  for MoE/ckpt-off; needs quality gate at 650M.
- Other found evidence: KeyStore pretrain -0.0216 BPB old 138M but breaks graph (SPEED-
  LEVERS-FINAL; not a FLOP cut); single wide FFN 2.2; LNS 2.7; all closed lines below
  stay closed.

Closed lines (do not revive without new mechanism + spec + gate): GaLore +0.237; ternary master 98.71% vs >=99 gate; int8 master 86.0%; priced exits/adaptive loop/MoR router exit@1=100% at 300 steps, loop_loss_weight driven 0.5->0.05; DEQ D1 P8 d2 .048 vs DEEP8 .816; JEPA +17.9% BPB/chance; MTP M2/M4 BPB 1.758/1.979 vs control 1.362, acceptance 10.84% vs 40% bar; CSA/HCA zero-shot relerr 0.69-0.92 (best hybrid 0.230); LSA CLOSE mass 0.838, selectors 0/4, oracle fails 3/4; TTT ~= gated delta <1pt, content tape read share 0.03%; 2:4 zeros 20% nonzeros; token merge +0.207, novelty order +0.174, cascade +0.057; MoE 1+1 at 191M lost by 0.4975 BPB (instrument defect, but the 1+1 shape itself is not a win; 2.2/2.1 use a different mechanism).

## 3. Ordered experiment plan (single card, GPU-hours ESTIMATE unless MEASURED)

Rates: plain 650M 0.895 s/step = 0.994 h per 4000 steps (MEASURED); AttnRes 1.10 s/step = 0.611 h per 2000 steps; estimates assume GPU0 free (currently Phase 0 at 12.7 GiB/100%).

| # | experiment | GPU-h | decision gate |
|---|---|---:|---|
| E0 | Prep (0 GPU): fix heldout manifest (pretrain-bound heldout 0 B; current 230,195 tok agentic-special manifest bpt 2.911783 vs config 3.63578); build external param/FLOP checker (meta-build reproduces 649,638,543 & module shares); fix loop graph instantiation OOM (configs line67 cuda_graph=true); snapshot; LR ladder probe 3-4 LR x 300 steps if budget allows (0.2-0.3 h) | 0 (+0.3) | gates block all: manifest nonzero + sha256; verifier matches <0.1%; graph replay or explicit no-graph; eval_batches=16 denominator recorded |
| E1 | Finish Phase 0 remaining b/c/d + complete a2 to 4000 steps (0.61 h); seed-8 pair for A/A2 or winning loop arm (~2.2 h) | 2-5 | AttnRes adopt iff delta BPB <= -0.02 at isoFLOP 4000 steps/2 seeds; loop adopt iff G-pay (B,C <= A-0.02), G-flat, G-supervision, G-gate; anchor iff G-anchor; else close loop line |
| E2 | Single wide SwiGLU d_ffn=10240 vs ffn2, config-only (4000 steps 0.994 h; optional 800-step 0.20 h) | 1.0-1.2 | adopt iff delta BPB <= -0.02 at isoFLOP (or <= +0.005 neutral/simpler); kill if > +0.005 worse |
| E3 | MoE pilot at 650M: meta shapes + 30-step timing/liveness (0.03 h); 800-step isoFLOP screen dense (0.20 h) vs E8k2 & E16k4 (~0.3-0.55 h each); if within +-0.03 extend 4000-equiv dense (0.994 h) + best MoE (~1.5-2.7 h) + seed-8 (1-1.5 h); Stage-2 fine-grained/no-shared only if Stage 1 passes | 1.5-6 | G-LIVE all layers L1-L6 step0+final; G-BPB <= dense+0.01 adopt (<= dense-0.05 confirmed), > dense+0.03 reject/close; G-FIT peak <=14.9 GiB; G-SPEED record wall; G-REASON not >2 pts worse; dropped=0 |
| E4 | Vocab 64k: validator fix + re-tokenize fixed bytes (CPU ~0.6 h single stream) + paired 650M 800-2000 steps | 0.2-0.5 | >=10% fewer tokens on manifest AND delta BPB per byte <= +0.01 (or isoFLOP <= -0.02); kill if not |
| E5 | Shape/width-depth at fixed 6N after init fan-in + LR slope fix: 4 widths x 4 LR x 1500 steps (4-6 h) + confirm 4000 steps (2 h); include LNS 0-FLOP arm and single-vs-double FFN diagnostic | 4-8 | init delta flat, LR slope fitted; adopt cell iff delta BPB <= -0.02 at isoFLOP vs baseline; kill if none |
| E6 | KDA:GQA ratio/placement 2:1 vs 3:1/4:1 (only after E1-E4): 2 arms x 1500-4000 steps | 1-2 | adopt iff delta BPB <= -0.02 isoFLOP, or >=5% F_arch saved with delta BPB <= +0.005 AND recall/needle probe passes; kill if > +0.02 or recall fails |
| E7 | Speed/executed-FLOPs probe: ckpt-off/selective/fp4-act-store timing+peak (0.2-0.5 h); fp4-dw resolvable gate rerun (0.66 h); gaussian ternary unit + 2000-step pair (0.3-0.5 h); fp4-dx graph probes <=30 min each | 1-3 | peak <=14.9 GiB and wall >=1.10x or F_exec -20% at |dBPB| <=0.02; precision adopt only wall >=1.10x at <= +0.02 BPB; kill on >+0.02 or segfault |
| E8 | Scale confirmation: winning stack at 100M-300M tokens (100M = 3.0 h plain, 9.1 h at 319.8M=local corpus max), then 500M-token full run only if local/streamed data exists (500M at 9146 tok/s = 15.2 h plain; AttnRes 1.23x ~18.7 h) | 3-19 | after E1-E7; 2-seed confirmation at >=100M tokens before shipping architecture; data manifest re-verified |

Total pre-long-run program: ~10-25 GPU-h (plus 500M run ~15-19 h if data available). Order rule: E0 gates -> E1 (Phase0/AttnRes) -> E2 -> E3 -> E4 -> E5 -> E6 -> E7 -> E8. E2/E4 CPU prep can overlap E1; GPU runs serial on one card. Every candidate keeps the standing flag->counter->external-verifier->gate chain; no claim from a run with a zero counter or missing verifier row (MissingReport rule).

### What must be measured before anyone may claim "cheapest FLOPs"

1. External parameter/FLOP verifier: meta-build total/active counts (body and +embed),
   `6*N_active`, core terms (GQA/KDA/conv), and recompute multiplier; match measured
   counters to <0.1%. Do not quote 6N alone as executed FLOPs (recompute +25-33%;
   core +3-5%).
2. Paired iso-FLOPs BPB at pre-registered gate, same seed/data/eval manifest contract
   (manifest tokens/bytes_per_token, eval_batches >=16, denominator printed); baseline is
   arm a 3.8689@3999 and must be re-run alongside the candidate in the same window.
3. At least 2 seeds or a measured noise floor for any claim near 0.02 BPB: current single
   seed trajectory swings 4.05-4.20-3.87 BPB across checkpoints (MEASURED arm a); 33M
   tokens is not converged and does not license scale claims.
4. Counters/verifier rows for every mechanism actually enabled (loop_fwd, kda/gqa fwd,
   attnres_msg/gamma, router grad/liveness/hits, ternary/lowbit read counts, ckpt_blocks,
   dropped=0); any zero counter voids the run.
5. Measured peak GiB and s/step at launch geometry (8192 tok/step) from the journal; FLOP
   claims never substitute measured wall-clock (hardware rate differs 5.3x fp4 forward vs
   bf16 dense) and wall claims never substitute FLOP accounting.
6. Iso-params control alongside iso-FLOPs (a cheaper smaller dense model can win at
   iso-FLOPs without any efficiency mechanism; a bigger MoE can win by capacity, not FLOP
   efficiency). Report total params, non-embedding params, active params, peak GiB.

## 4. What blocks us (numbers)

**Memory ceiling.** MEASURED peak 10.067 GiB at 649.6M = 16.6 B/param at 8192 tok/step (static 7 B/p per brief; 8 B/p incl EMA measured Tier-2: weights bf16 2 + grads 2 + Adam8bit 2 + EMA 2). Linear ceiling 14.9 GiB / 16.6 B/p = ~0.96B total params; a constant-overhead model gives ~1.2-1.3B (headroom 4.8 GiB buys ~600M extra at 8 B/p). Safe MoE budget <=0.85-0.90B total. 3B monolithic = 23.05 GiB vs 14.9 usable (+8.15 GiB, 1.55x over), EMA-off 17.69 GiB still over; staged 3B <=8.5 GiB/stage feasible but buys zero FLOP savings (RESEARCH50-staged-moe §0). Loop arms need graph instantiation memory (b/c/d currently OOM at 16 GB). Disk: /home 59G free (88% used), full ckpt ~4.9 GB at 650M (goal) -> retention must be capped (~10 checkpoints max); checkpoint econ 2.2 GiB, full 6.7 GiB (RESEARCH50-checkpoint-io).

**Data.** Local pretrain corpus 319.8M tokens (639,551,356 B train.bin = 319.78M uint16 tokens) = 0.49 tokens/param for 650M vs Chinchilla 20 tok/p = 13.0B tokens (12B rung), and 32.77M-token experiments = 0.05 tok/p (10.2% of one epoch). A 500M-token run exceeds the entire local corpus by 1.56x; either cap at <=319.8M tokens or accept epoch 2 (<=4 epochs ~fresh per Muennighoff PAPER; chat/agent pools much smaller, agent effective-unique gate ~38.3M at 191M place). Heldout is broken as a pretrain benchmark: pretrain-bound heldout.bin is 0 B; runs use data-agentic-special/heldout.bin = 460,390 B = 230,195 tokens, kind agentic-sft, manifest bytes_per_token 2.911783 (config says 3.63578; eval journal matches manifest), eval_batches=16 consumes 131,072 tokens = 57% of it (batches=2 = 7%), windows may overlap; domain is agentic-special not pretrain. Tokenizer32k carried 5 added ids 32768..32772 on disk (vocab 32773); 64k tokenizer needs validator change. Data wall for new tokens not solved: no streaming corpus configured locally beyond 0.32B.

**Speed.** 0.895 s/step @ 8192 tok = 9146 tok/s; 4000 steps = 0.994 GPU-h; 319.8M tokens = 39,038 steps = 9.7 h at plain rate; 500M = 15.2 h; 2B ~67.8 h. Effective 35.7 TFLOP/s on 6N = 39.4% of 90.5 TF dense peak; lowbit GEMM share 0.3203 at 650M (68% non-GEMM); forward fp4 483 TF vs bf16 backward 81 TF; graph capture segfault at HEAD cd1ece8 2026-12-16 smoke (catch-22: snapshot arm a replay works, new HEAD needs fix); fp4-dx under graph segfault (K1-K10); ckpt-off OOM at large batch; single card serializes all 10-25 GPU-h of experiments; GPU0 currently 12,666 MiB / 16,303 MiB at 100% (Phase 0 running).

**Benchmarkability.** Only held-out BPB exists; no downstream/reasoning/agent eval run (AA components none, MMLU none, Terminal-Bench 0/21, pass@k gap 0 pre-fix; BPB is not IQ, FRONTIER_10_SPEC R7). Single seed (seed 7) everywhere, no variance estimate; BPB at 32.77M tokens/650M is far from converged; LR is smoke fit-probe 5e-6 (no production-LR probe); eval denominator tiny/domain-mismatched; FLOP convention not externally verified (core+recompute omitted = +28-38% understatement of executed FLOPs); "isoFLOP" has not been enforced in past two-arm comparisons (Phase 0 arm budgets use layer-apps not FLOPs/core); comparison noise across old runs mixes denominators (metric correction 1.0336 in old notes). Fix the manifest, verifier, seed-2 replication, and downstream eval before any "cheapest FLOPs" or "strongest architecture" claim is public.

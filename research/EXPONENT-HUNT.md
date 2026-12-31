# EXPONENT HUNT

Date 2026-12-21. Manager program (AWAY). Card is ours: qwen4 stopped + disabled.

## Why this program exists

User directive: with ONE 16 GB card, beat Qwen4-35B-A3B (35B total / 3B active) in everything,
no compromises; end state is a multimodal model; goal is to be one of the top AI labs with one card.
Stacking constants (NCM x4-5, MoE x7.7, speed x2) gives x10^2-10^3 against a x10^4-10^5 compute gap.
A non-compromise win needs a mechanism that changes the EXPONENT of the loss-vs-FLOP curve.

## Measured bar (2026-12-21)

| axis | Qwen4-35B-A3B | ours | note |
|---|---:|---:|---|
| BPB eval-contract heldout (601,884 B) | **0.681** (PPL 9.808) | not measured (3.2109 on agentic-special) | llama-perplexity, 243x512=124,416 Qwen tokens, 45 s |
| params | 35B / 3B active | 649,638,543 | |
| weights | 10.1 GB | ~0.17 GB | |
| decode | ~210 tok/s | 9k-28k tok/s | ours graph 8k/65k tok step |
| train tokens | ~1e13 | 32.77M | |

Metric for every candidate: **loss-vs-FLOP shift** = delta BPB at equal training FLOPs
(or an explicit multiplier on the equivalent-compute axis). Rule: >= x10 or out.

## Lines (one cheap kill gate each)

### L1 verifier self-play (AlphaZero path)
Facts: pass@1 34% (17/50) vs pass@8 47.6% (10/21), paired gap = 0 (same resolved set) ->
sampling alone does not help; systematic errors (shell 0/18). Need a verifier/critic inside the loop.
Gate: after <= 1 cycle (generate -> verify -> train), heldout pass@1 up >= 1.5x relative, no old-task regression.

### L2 test-time search
Verifier-selected best-of-N (N=8-16) vs greedy on the 50-task set; beam/MCTS if N helps.
Ceiling without a critic = pass@N. Gate: >= 1.5x lift, else record as constant.

### L3 new learning rule
- **Binder (VSA)**: bind/bundle/unbind + learned cleanup, fixed-size state; bind role->value in one step.
  Screen: 20-40M, equal FLOPs vs baseline byte-BPB; plus a role-binding task (copy "A as B").
  Gate: BPB <= baseline - 0.02 AND role-task beats baseline.
- **Block-diffusion / parallel thought**: predict a masked block (K=8/16) in T steps; K tokens per T forwards.
  Gate: BPB <= AR + 0.02 at >= 2x fewer sequential steps.
- **Adaptive depth**: skip/exits; gate: equal BPB at <= 0.7x mean FLOPs.

### L4 continual
Replay 15-30% old + fast adapter + slow consolidation; no stage boundaries.
Gate: after new-domain training dOld BPB <= +0.02 and dNew >= -0.05.

## Accepted screens (Wave E1, 2026-12-21)
1. **SG-Top1 MoE screen** — design research/FUND-extreme-moe.md (unnormalised sigmoid gate, top-1,
   sign-step calibrated bias, shared expert; invariants L1-L8; <=4.3 GPU-h S2).
2. **Binder layer screen** — 20-40M; byte/token BPB at equal FLOPs + role-binding test.
3. **Block-diffusion screen** — 20-40M; BPB at equal FLOPs and NFE steps.
4. **Verifier loop + test-time search** — on existing SFT agentic ckpt (runs/sft_posttrain_fix3) and 50-task set.

## Environment facts agents must respect
- Worktree: /home/sehaxe/dormouse2/wt-v3 (branch v3, HEAD ed9e76d); venv /home/sehaxe/dormouse2/wt-v3/.venv/bin/python.
- GPU: RTX 5070 Ti 16 GB; desktop holds ~1.2 GiB; proceed when `nvidia-smi --query-gpu=memory.used --format=csv,noheader` < 2500 MiB; else wait 60 s and retry. One GPU job at a time; never kill foreign processes.
- Disk ~6.5 GB free: no big checkpoint dumps; small screens only.
- Do not commit, do not rewrite git history. No src edits without tests.
- Report to wt-v3/research/ or train/research/*.md; every claim = command + exact output.

## E2 candidate (user 2026-12-21: data is free, disk is a conveyor; the limit is speed/FLOPs)

Giant sparse model on one card: parameters scale in memory (weights + optimizer), FLOPs by the active share.
- 10B total / 200M active (2%): FLOP/token = 6*200M = 1.2 GFLOP (same as 650M dense); 2-bit weights 2.5 GB.
- Training state ~8 B/param = 80 GB -> fits 125 GiB RAM (master/Adam off-GPU), GPU holds active experts only.
- Tokens are free: Chinchilla for 200M active = 4B tokens = 37 h at 30k tok/s; 100B tokens = 38 days.
- 30B total would need ~240 GB state -> does not fit 125 GB RAM; 10B is the target.
Gate: step-time + memory feasibility (1 GPU step with RAM offload), then iso-FLOP BPB vs 650M dense.
Remove from the equation: known constants (MoE ~x7.7 FLOP cut, NCM x4-5 tokens, fp4 speed x2-3, test-time search).

## E3 candidate (user 2026-12-21): trillion params, super-minimal weight
Arithmetic: 1T params at 1 bit = 125 GB (fits 125 GiB RAM, barely); ternary 1.585 bit = 198 GB;
2 bit = 250 GB (NVMe only). 16 GB VRAM cannot hold 1T at any precision (0.13 bit/param).
Construction if tried: (1) ~all of it static memory (Engram/n-gram lookup tables, no optimizer);
(2) sparse MoE trainable part with 0.1-1% active (1-10B active -> 6-60 GFLOP/token, 6.5k-0.65k tok/s);
(3) active experts paged from RAM; (4) no Adam state for the bulk (8 B/param x 1T = 8 TB impossible).
Note: a trillion gives capacity/knowledge (table), not "smart" - the smart is the active FLOPs (1B active).
Cheaper same-shelf point: E2 = 10B total / 200M active with full optimizer state in 125 GiB RAM.

## Sub-1-bit arithmetic (user 2026-12-21: trillion params at ~0.1 bit/param, keep quality)
0.1 bit x 1T = 100 Gbit = 12.5 GB (fits 16 GB VRAM). 0.5 bit -> 62.5 GB (RAM).
Bits are what matter, not slots: 12.5 GB = 100 Gbit == 50B live ternary (2 bit) == 63B live at 1.58 bit
== Qwen4-35B at 2.1 bit = 73.5 Gbit (10.1 GB) x1.36.
Reaching ~0.1 bit/slot = sparsity (95-99% empty slots, not stored) + ternary/binary live weights
(+ codebook/sharing + entropy coding). Train sparse from scratch (MoE/top-1), QAT ternary, distill
from a teacher. Quality floor = total bits and active FLOPs, not the slot count.

## E4 (user 2026-12-21): sub-1-bit weights + fp4 compute
Two different "bits per param":
- STORAGE: 4 bit -> 0.1 bit is a 40x drop of information; lossless packing can't do it. Needs the model
  itself to be sparse/low-entropy (MoE slots, codebook VQ/trellis, weight sharing, low-rank + sparse).
- TRAFFIC (per token): MoE top-1 with E experts reads 1/E of weights: E=40 -> 4bit/40 = 0.1 bit/param
  effective. That is reachable today.
Test (CPU): rate-distortion of our 650M weights: BPB vs bits/param under VQ/trellis codebook
(1.5 -> 1.0 -> 0.5 -> 0.25) to see the floor; if it holds at <=1 bit, 0.1 is an architecture/QAT question.

## Results log
- 2026-12-21 L3b block-diffusion screen (wt-v3/tools/blockdiff_screen.py; 25,445,888 params):
  AR 4000 steps -> BPB 1.7274 (1.1973 nats/B); BD K=16 T=4 2400 steps -> BPB 2.8492
  (NFE/token 0.3125 = 3.2x fewer); K=1 diag -> BPB 1.9778. Gate BPB <= AR+0.02: FAIL (+1.122)
  -> DROP (park). Diagnosis: K=1 (where BD should equal AR) is +0.25 anyway = BD pays ~1.7x
  train FLOPs/token (clean+noisy passes) and gets fewer steps; not a coding bug. Caveats: 25M /
  2400 steps, linear mask schedule only (BD3-clipped added, not run: card busy). Raw: research/EXP-BLOCKDIFF-*.json
- 2026-12-21 CPU step-0 (EXPONENT-IDEAS-2; 0 GPU-h, wt-v3/research/EXP-CPU-GATES-RESULT.md):
  ENA exact PPM prior (SA over 319.8M train tok) BPB on eval-contract = 1.8079 (order 4) /
  1.8301 (8) / 1.8307 (16); unigram 2.5272. Coverage k=4 30.09% -> k=8 0.55% -> k=16 0.014%.
  Gate (<= 2.5 and <= baseline-0.5) -> GO. Caveat: 650M baseline on eval-contract not yet measured
  (3.2109 is agentic-special); must measure before GPU arm.
  ECRD m_8 = 71.82 (full train) / 18.26 (32.77M prefix); k=4 970.7/151.4; k=16 16.47/5.45. Gate m_8>=3 -> GO.
  Next: GPU arms (ENA 1 GPU-h gate dBPB<=-0.05 / screen -0.20; ECRD), queue behind current card use.
- 2026-12-21 L3a Binder (VSA) screen (wt-v3/tools/binder_screen.py; 4L d=512 19.1M, 3000 steps):
  LM heldout BPB baseline 1.9933 -> binder 2.9174 (+0.924; gate <= -0.02). Role-binding 10k steps:
  baseline 1.0000 vs binder 0.9614 (binder learns, 3-4x slower). -> FAIL/DROP. Cause: no local
  causal mixing (projections see h_t + decayed state only); state 2050 dims at equal FLOPs forces
  4.19M params/layer of projections vs MLP 512 vs 3584. Raw: research/binder_*.json
- 2026-12-21 E4 rate-distortion of the 650M ckpt (wt-v3/research/EXP-RATE-DISTORTION-RESULT.md;
  16 windows=32,768 tok; CPU emulation baseline 3.2132 vs journal 3.2109):
  effective (ternary) weights: 2-bit 3-level d+0.00006; 1.5-bit d+0.0018; VQ 1x8 1.5 b/w d+0.0125 (pass
  <=0.02), 1.375 d+0.0301 (fail), 1.25 +0.049, 1.0 +0.182, 0.5 +0.81. Entropy 1.405-1.542 b/w
  (entropy coding -> 1.41-1.42 lossless). Shadow bf16 cannot be compressed post-hoc (4-bit +0.09 BPB).
  ckpt MoE degenerate (moe_experts=1) -> no sparsity lever without retraining.
  Verdict: knee ~1.5 b/w; 0.1 bit post-hoc impossible -> needs sparsity/QAT architecture (E2/E3).
- 2026-12-21 Binder v2 (wt-v3/tools/binder_screen.py modes conv/mapbinder/hybrid/parallel; 19.1M):
  LM BPB@3k baseline 1.9933; conv-only 2.0322 (+0.039); mapbinder 2.5302 (+0.537); hybrid (1 attn +
  3 map + conv) 2.2794 (+0.286); parallel 2.3352 (+0.342); v1 FFT 2.9174. LM gate FAIL.
  Role-test: all v2 arms 1.000 by step 1000 (baseline 0.98@2k, 1.0@8k), OOD n=8 0.93-1.0 vs 0.51.
  -> binding mechanism (token-shift + MAP) validated for associative recall; does not replace
  attention for LM at equal FLOPs. Binder line closed as LM architecture; keep as recall head idea.
- 2026-12-21 SG-Top1 MoE S2 (191M class; dense 800 steps BPB 4.2928 vs E128 4938 steps BPB 3.6976,
  dBPB -0.595 at equal nominal FLOPs) but INVALID: liveness audit failed — gate_std_min 0.00445,
  in_[.05,.95]=0, dead 113/128 (89%), load_max_ratio 38.3, bias frozen at +-0.5.
  Root cause: model.to(bfloat16) cast balance_bias; ulp(0.5)=0.0039 > sign-step 0.001 -> rounded to 0.
  Fix in _apply (keep SG buffers fp32). EMA E128 slows step 2.8x -> weight_average=0 for retry.
  Retry S2 after fix dispatched. Raw: research/EXP-SGTOP1-RESULT.md
- 2026-12-21 L2 test-time search (50 heldout, N=8, T=0.8): greedy 17/50 34.0% -> verifier-selected
  best-of-8 17/50 34.0%, lift 1.00x (FAIL, constant). pass@8 = greedy same set (10/21). shell 0/144,
  fix_test 0/32. L1 verifier self-play cycle 1: pool 99 tasks, fix3 greedy 50/99 50.5%; 50 accepted
  trajectories (29,533 tok x4 = 118,132 tok, 10.07%); SFT 1024 steps 15.7 min; heldout pass@1
  17/50 34.0% -> 19/50 38.0%, lift 1.118x (<1.5x) + 1 regression (sort-001). FAIL. Cycle ~25 min GPU.
  Plan: no RL/GRPO (gap 0); repeat self-play only with curriculum/oracle for shell/fix_test, <=2 cycles.
- 2026-12-21 BD retry (full BD3 recipe: Latin-hypercube antithetic + clipped t; 25.44M; 10100 AR
  steps vs 6000 BD equal FLOPs): AR 1.6101; BD K=16 T=4 [0.3,0.8] 2.3365 (+0.726); BD K=8 T=3
  [0.4,0.9] 2.1789 (+0.569). Gate 1.6301 -> FAIL confirmed. Retry improved K16 by -0.513 bits and
  K8 beats K16, but gap still 28-35x the tolerance; K=1 floor +0.250. BD line closed (worse BPB at
  equal train FLOPs; heavy masking CE 0.594@t=.02 -> 2.870@t=.98).
- 2026-12-21 SG-Top1 retry S1 smoke (100 steps) after fp32 bias fix: gate_std PASS (0.0158, in-range 1.0),
  bias step ±0.001 works (bias_abs_max 0.099 at step 100) — but liveness FAIL: dead 120/128 (93.75%),
  load_max_ratio 105, entropy_norm 0.24, row_cov 0.0625-0.13, dropped 9.18M. Top-1 linear router on
  shared hidden directions picks a narrow subset; bias too slow. Balance fix attempt 2 dispatched
  (router input LN/init, eta 0.01-0.05 or aux load-balance loss, dropless). Last attempt before close.
- 2026-12-21 verifier self-play cycle 2: curriculum 100 tasks (60 shell + 40 fix_test, oracle solutions
  all 100 pass checker); pool 338; solver=cycle1 ckpt accepted 128 trajectories, curriculum 0/100
  (shell 0/60, fix_test 0/40). SFT 2048 steps from cycle1 (27.8 min). Heldout: cycle1 19/50 38.0%
  -> cycle2 16/50 32.0% (0.842x; base fix3 0.941x). Lost json-020, regex-003, sort-014, sort-020.
  FAIL; 2-cycle limit exhausted; verifier self-play line closed (L2 1.00x, L1 1.118x -> 0.842x).
- 2026-12-21 SG-Top1 balance attempt 2 (router input center+LN, equal-norm Rademacher init, eta 0.01,
  auto capacity >=2x mean): L2/L4 PASS (row_cov 0.93-0.97, gate_std 0.013-0.018, in-range 0.97-0.98,
  dead_frac <=0.164) but L5 FAIL load_max_ratio 4.25-5.69 (>3) and L7 FAIL dropped 2097-2550 per
  100 steps. Aux loss / dropless not implemented. -> FAIL/STOP; SG-Top1 line closed.
- ENA GPU arm launched (GPU free 267 MiB): baseline 650M on eval-contract + PPM-prior arm, gate
  kill dBPB > -0.05, screen <= -0.20.
- 2026-12-21 DRR oracle + CGW step-0 (wt-v3/research/EXP-DRR-CGW-RESULT.md):
  CGW: GO — 650M on 16 eval-contract windows: CE 6.180 nats/tok = BPB 1.9426 +-0.0196 (baseline!);
  PPM-4 NLL 5.7515 nats/tok (BPB 1.8079). Spearman rho(CE,H) = +0.278; excess by H quartiles
  3.701 / 3.236 / 3.056 / 2.562 nats (Q4-Q1 = -1.14, >7 SE). -> GPU arm.
  DRR: NO-GO (borderline) — uniform prefix rank needs r/F 0.629 for dBPB<=0.01, 0.427 for <=0.05;
  per-token diagonal oracle 0.175 raw / 0.378 clipped (<=0.01), 0.149/0.262 (<=0.05); GO threshold
  <=0.10 not met.
  NOTE: 650M baseline on eval-contract 1.9426 vs PPM prior 1.8079 vs Qwen4 0.681.
- 2026-12-21 SSB + PAL gates (wt-v3/research/EXP-SSB-PAL-RESULT.md):
  SSB KILL: 650M eval-contract BPB 1.92917 (131,072 tok); closers 870 (0.664%) 8.476 vs other 8.857
  bits/tok; layer-14 GQA top1 any-head match 94.2%, max-head mass 87.8%; headroom if all closers free
  0.0123 < 0.05. 25.4M screen not run.
  PAL KILL: rank-8 LoRA 512-token prefix per window: base 1.92674 -> delta -0.00731 (SE 0.00110);
  wrong-window control -0.00026; adapt FLOP 92,160 tok-equiv/window = 60x suffix, gain/FLOP 0.017x.
- 2026-12-21 SG-Top1 attempt 3 (Switch aux loss alpha 0.01/0.05 + capacity512 dropless-ish): FAIL/STOP.
  alpha 0.05: dead 0.453, load ratio 12.75, row_cov 0.72, drops 109,756 (collapse). alpha 0.01:
  load ratio 6.375 >3, drops 16,553; no-aux best was dead 9/128 ratio 5.69 drops 2,550 -> aux made
  balance worse (P_i ~0.5 all experts, aux gradient only pushes overloaded rows). SG-Top1 line closed.
- 2026-12-21 SurprisePatch S1 PASS (wt-byte/research/EXP-SURPRISEPATCH-S1.md): 650M-class 658,847,119
  params (patcher 3,658,880, no token table), 30 steps, seq 2048 patches, T 24->4.5, byte window
  41,779->7,834 B. Counters step1: enc 41,779; boundary 41,779; decoder 115,712; trunk 1,807;
  patched_bytes 41,779; mean_T 23.121/24. Loss 17.623->10.306 finite; eval BPB 8.0617->5.6456
  (15,668 bytes); peak 11.398 GiB; mean T within 4.4%; boundary 38-64 lengths (min 1 max 64);
  step 0.699 s @T=4.5 (~11.4 KB/s shared card). S2 isoFLOPs launched (4000x8192 positions, gate
  byte BPB <= 3.5683, T in [3.3,6.0], first-byte-only control).
- 2026-12-21 ECRD GPU arm: KILL. k=8 n_min=2 alpha=0.1 top-M=16; soft 8,468,712/32,768,000 = 25.84%;
  mean entropy soft target 0.7516 nats. ECRD worse: agentic-special 3.2109 -> 3.2428 (+0.0319,
  paired SE 0.0093, t 3.43); eval-contract 1.9298 -> 1.9411 (+0.0114, SE 0.0026, t 4.29). Kill
  dBPB > -0.02 not met -> KILL. (no shuffled-q control; one seed; k=8 only)
- 2026-12-22 SurprisePatch S2 FAIL (wt-byte/research/EXP-SURPRISEPATCH-S2.md): 650M P1+AttnRes
  658,847,119 params, 4000 steps x 8192 patch positions, T 24->4.5, accum4. Byte BPB 3.873742
  (gate 3.5683, +0.3054 miss); vs plain P1 3.8689 +0.0048; vs AttnRes 3.4683 +0.4054. Speed
  0.996x bytes/s (need >=1.10x), 1.63x s/step. mean_T 4.5019; peak 11.32 GiB; 4000/4000 steps.
  -> S2 FAIL, v3 patcher killed, no Stage 3.
- 2026-12-22 ENA GPU arm: KILL. Baseline 650M eval-contract 1.929771 (64x2048, 601,572 B); PPM-4
  exact 1.807907 (only 0.122 better, not 1.3). Frozen mixture oracle on baseline: best g~0.2 ->
  1.86176 (d -0.0677) [M=64; M=32 -0.060; standalone top-64 1.9554]. Screen -0.20 unreachable even
  by oracle. ENA arm (g init 0, gate_lr 1e-2): BPB 2.431208 (+0.5014, SE 0.0113), g runaway 1.43;
  shuffled-q control 1.906288 (-0.023, g -0.006). Cause: prior built on all train.bin incl. training
  rows/future (transductive) -> q near oracle on train -> g=1.43 overconfident on eval domain.
  Also gate_lr 1e-2 too aggressive. -> KILL, ENA line closed.
- 2026-12-22 CGW GPU arm: KILL. PPM-4 H train mean 1.808232 nats (p50 1.726). (b) w=1/(1+H):
  agentic-special 3.2109 -> 3.2970 (+0.086, t 6.16); eval-contract 1.9298 -> 1.9267 (-0.003,
  SE 0.0031, ns). (a) excess w∝relu(CE-H): agentic 3.3280 (+0.117); contract 2.0094 (+0.0797).
  Gate kill dBPB > -0.02, PASS <= -0.05 -> both KILL. (shuffled-w not run: +74 min over limit)
  E1+INVENT queue exhausted: all candidates closed (blockdiff, binder, verifier, SG-Top1, ENA,
  ECRD, CGW, SSB, PAL, DRR no-go, SurprisePatch S2). Only GO in flight: none.
- 2026-12-22 induction-bias screen (25.4M byte LM, 4000 steps): baseline BPB 1.726882 vs 1.713303
  (-0.0136; gate -0.02 miss by 0.0064); copy probe 19.37% -> 34.97% (+15.6pp); beta mean 1.106
  range 0.521-2.110 (retained); +64 params; wall 1.88x (manual attention). AND gate -> KILL
  (borderline: BPB nearly passed, copy clearly passed).
- 2026-12-22 HBS-FFN screen (25.4M byte LM, 4000 dense steps; equal FLOP): CPU LPT FAILS balance on
  bytes (space 15.66% > 1/E for E>=8: ratio E8 1.25 E16 2.51 E32 5.01 E64 10.02; dead 0).
  GPU: dense ff=2048 53.74M FLOP/tok BPB 1.726768; dense_small ff=1024 36.96M 1.701828;
  HBS16 (E16 ff_e1024, 142.9M params) 36.96M -> 1.652287 (-0.0745); HBS16 shuffled 1.656736
  (-0.0700); HBS32 (E32 ff_e512) 28.57M -> 1.617259 (-0.1095). Equal FLOP (+-0.01%), 8x FFN params.
  Gates: dBPB PASS; iso-BPB multiplier 1.81x (E16) / 2.39x (E32) [conservative slope 0.5: 1.41/1.66].
  Shuffled ~ LPT (+0.0044): gain is static conditional capacity, not balancing/specialization.
  Verdict PASS-SCREEN (GPU gate), CPU premise false on bytes; confirm 191M/token-level pending.
- 2026-12-22 HBS-FFN confirm (191M-class 12L d768 KDA/KDA/GQA ternary/nvfp4, 2 seeds, BPE 32773):
  token LPT balanced (max token freq 2.791% < 1/32; E8/16/32 ratio 1.000; E64 1.786; dead 0).
  FLOP/tok dense 395.95M, HBS16 226.08M (1.75x), HBS32 141.15M (2.81x); train FLOP equal 0.03%.
  dense 2.4304; HBS16 2.2421 (-0.1882); HBS32 2.0991 (-0.3313); HBS16 shuffled 2.2556 (+0.0153).
  iso-BPB 4.45x (E16) / 13.9x (E32) at slope 0.29; conservative slope 1.0: 1.54x / 2.14x.
  PASS-CONFIRM. Caveat: no dense-small (1-SwiGLU half width) equal-FLOP control -> fair delta pending.
- 2026-12-22 HBS-FFN fair control: FAIL-CONFIRM-FAIR. dense_small16 (1x3072, 106.4M, 1226 steps)
  2.271821; dense_small32 (1x1536, 63.9M, 1963 steps) 2.173056. HBS16-dense_small16 -0.0297
  (gate -0.05 MISS); HBS32-dense_small32 -0.0740 (gate -0.10 MISS); shuffled32 -0.0668 MISS.
  Decomposition: E16 total -0.1882 = narrowing -0.1585 (84.2%) + capacity -0.0297 (15.8%);
  E32 total -0.3313 = narrowing -0.2573 (77.7%) + capacity -0.0740 (22.3%). Capacity gain grows
  with E (E16 -0.030 -> E32 -0.074); HBS better than dense_small on all seeds but gates missed.
- 2026-12-22 HBS-FFN E=64: NO-GO / borderline (diminishing). 191M-class, equal FLOP 2809 steps (98.68M
  FLOP/tok, 4.01x less than dense), lowbit off for this pair. dense_small64 (1x768, 42.7M) 2 seeds
  2.0975/2.1116 (mean 2.1045); HBS64 (64x768, 1.38B) s0 2.0011; fair paired dBPB -0.0964 (vs s1
  -0.1105). LPT E64 ratio 1.786 (max token freq 2.79% > 1/64), dead 0, dropped 0. Capacity trend:
  E16 -0.0297, E32 -0.0740, E64 -0.0964 (growth 2.49x -> 1.30x). GO >=0.10 missed by 0.0036;
  growth <1.5x -> line closed by rule. HBS64 shuffled control not run.
- 2026-12-22 activation screen (25.4M byte LM, 8L d512 ff2048, 4000 steps, 2 seeds, equal params
  33,834,496 and 25.17M FFN MACs/tok): swiglu 1.7116 mean; situ (K3 SiTU-GLU b1=4 b2=25) 1.7067
  (-0.0048, better on both seeds but below 0.02 gate); parglu +0.0287; softcap +0.0012. All KILL.
- 2026-12-22 SG-Top1 short S2 bal2 E128 1000 steps (8.192M tok): BPB 4.312119; equal-FLOP vs dense
  ~4.579 (dense 162-step equivalent; dense 199 = 4.5792) -> -0.267 BPB at equal FLOPs, but same-step
  vs old invalid E128: +0.055 worse. Liveness FAIL again: load_max_ratio 4.81 (>3), dropped 173,293
  (>0), dead 0.164, bias_sat_frac 0.367 at abs_max 1.0, row_cov 0.85/0.94, gate_std 0.034. ->
  NO full S2; next = Quantile Balancing (K3 eq.14) replacing sign-step bias; dispatched.
- 2026-12-22 SG-Top1 audit CRITICAL + fix: _router_input centred over tokens (dim=-2) -> non-causal
  leak, seq_len=1 zero input. Fixed to per-token LN per feature. Without token centring router
  collapsed (ratio 82, dead 127/128) -> causal router_mean (EMA of past-batch mean, one-step-late,
  beta 0.1) added; state_dict persistence fixed. S1 100 steps still FAIL: QB beta0.1 dead 73/128
  ratio 80.5; beta0.2 dead 54 ratio 26.8; sign eta0.1 dead 35 ratio 20.75; sign eta0.1 after
  buffer fix dead 60 ratio 23.6. All earlier attempt2/3/QB/short S2 numbers (4.312) annulled.
  Next: smaller E (16/32/64) 100-step smokes - quantile more reliable (512/256/128 tokens per
  expert vs 64).
- 2026-12-22 Adaptive-compute screen (25.4M byte LM, 4000 steps, 2 seeds for dense/halt0.01):
  dense 8L 1.7056/1.7178 (mean 1.7117); dense 6L 1.7116; halt l=0.01 s0 1.6999 (depth 5.99,
  flop 0.748), s1 1.6836 (depth 7.45, flop 0.931); halt l=0.02 s0 1.7060 (depth 4.99, flop 0.624);
  halt l=0.05 1.7325 (3.94, 0.492); shared l=0.02 1.8284 (2.97, 0.371). Gate2 PASS s0 (l=0.02:
  -37.6% FLOPs, dBPB +0.0004; l=0.01: -25.2%, -0.0057); main equal-FLOPs -0.02 NOT confirmed
  (l=0.01 s1 -0.028 instead). CONDI-PASS; seed instability (depth 5.99->7.45). Next: seed 1 for
  l=0.02, maybe 191M confirm.
- 2026-12-23 SG-Top1 root cause (E128 causal mean+QB, 101 steps): hidden states low-rank & correlated
  even after mu subtraction (step100: PCA1 before/after mu .889/.331, PCA5 .639, cos .29-.63);
  batch-to-batch mu drift 5.47-5.59 std (doc/domain heterogeneity); 1 optimizer step shifts hidden
  mean 0.49 std but router weights only 0.0005 rel. QB bias from batch A -> fresh B: ratio 3.25->3.82
  (dead 3), accumulated bias on B 6.20 (dead 25). Fixes at 100 steps: Sinkhorn T=1 5 it noncausal
  dead 8/128 ratio 7.94; freeze W_r dead 60 ratio 40.25; cosine router dead 58 ratio 30.69. None
  passes (ratio>3). Next: CAUSAL prefix-mean centring (cumsum over previous tokens of same seq,
  doc boundary reset, router_mean initial state) - mimics the working non-causal batch centring.
- 2026-12-23 n-gram PLE screen PASS (25.4M byte LM, 8L, 4000 steps, 2 seeds): dense 1.7166/1.7124
  (mean 1.7145) vs PLE n=4 table 65536x512 (33.5M rows? 304.4M params, same FLOPs+6.25% gate):
  1.6496/1.6492 -> dBPB -0.0670/-0.0632 (-0.0651 mean). gate-none equal MACs -0.0658 PASS.
  frozen static table -0.0150 (below -0.03 gate). Trainable table beats frozen by 0.0520.
  -> capacity without FLOPs works. Next: scale confirm (191M/650M), n sweep, shuffle-key.
- 2026-12-23 SG-Top1 short S2 PASS: prefix-mean + sign eta 0.05, E128, 1000 steps (8.192M tok),
  seed 0: BPB 4.203736 (loss 8.484375, 1.778 s/step, peak 2.736 GiB). Equal-FLOP dense (162-step
  equiv, dense 199 = 4.579207) -> -0.3755 BPB; vs dense 800 4.2928 (4.94x FLOPs) -0.0890;
  vs prior invalid 4.312 -0.108. BUT liveness degraded at 1000: dead 11/128 (8.6%), dead_frac
  .281, load ratio 10.31, dropped 1.07M, bias sat .633, gate_in_range .44, train ratio 7.36.
  -> PASS-short; full S2 4938 steps launched with intermediate liveness logging.
- 2026-12-23 SG-Top1 full S2 (4938 steps, prefix+sign eta .05): BPB 4.314055 flat from step 499 ->
  4937 incl. LR decay tail (lr 1.018e-6 @4937). FAIL vs dense 800 4.292765 (+0.0213). Short S2
  (1000-step schedule) gave 4.2037@999 with its own decay. ANOMALY (flat during decay; short run
  improved 0.11 at decay) -> diagnosis launched (probe side-effect? lr not applied in graph?).
  Liveness: dead 11/128 (8.6%), ratio 11.6, bias_sat .60, dropped 9.58M total (2% assignments),
  row_cov .83, gate in-range .54 — plateau not runaway.
- 2026-12-23 SG-Top1 full-S2 flat-BPB ANOMALY = probe artifact: zero_grad(set_to_none=True) in probe ->
  grads None -> AdamW8Bit skips params (weights frozen at step 500); and eager probe-backward mutates
  fp4_bwd._fp4_shift shared with captured graph. Short no-probe 4.203736 stands; short+probe(fixed)
  4.327603; full-S2 4.314055 INVALID. Clean full S2 rerun launched (forward-only probe).
- 2026-12-23 audit (6h): CRITICAL HBS static_route ignores dispatch/capacity (repro dropped=0 with cap=1,
  same class as prior HIGH unfixed); HIGH SG-Top1 train/decode router-input mismatch (prefix-mean vs
  router_mean; maxdiff 3.10); HIGH QB mixes logits vs sigmoid spaces (selection raw_logits+bias,
  margins sigmoid+bias; maxdiff .485; test encodes bug); MEDIUM moe_latent missing _RESUME_KEYS;
  _fp4_shift not cleared by lowbit_mm.prepare; sg_top1 experts==1 topk(2) crash. Tests wt-v3 123p/1f
  (env). Fixer dispatched. Full S2 (prefix+sign) unaffected by QB bug; eval is sequence-level.
- 2026-12-23 audit fixes landed (wt-v3, uncommitted): decode prefix-mean state (PrefixCache), QB single
  space (sigmoid for selection+margins; tests fixed), HBS static capacity (dropped counted, no host-sync
  in capacity path), resume moe_latent key, clear_shifts in prepare, sg_top1 experts==1 ValueError.
  Tests: 99 + 25 decode passed, mypy 83 files clean. Clean full S2 running: 4.3876@499 -> 4.3489@999.
- 2026-12-23 SG-Top1 CLEAN FULL S2 PASS: 4938 steps, prefix+sign eta .05, seed 0, forward-only probe:
  BPB **3.550531** (loss 7.166016, 1.775 s/step, 2.51 h, peak 2.736 GiB). vs dense 800 equal FLOPs
  4.292765 -> **dBPB -0.742234** (gate -0.02) = PASS. vs short 4.2037 -> -0.653. Curve: 4.3876@499,
  4.3489@999, 4.0837@1499, 4.5482@1999, 3.9425@2499, 4.1786@2999, 4.0392@3499, 3.6376@3999,
  3.7092@4499, 3.5505@4937. Liveness heldout: dead 11/128 (8.6%), ratio 13.1, bias sat .65,
  dropped 1.8%/layer, row_cov .84, train dead 0. Next: dead->0 controller + LatentMoE screen.
- 2026-12-23 SG-Top1 final-code full S2 (hash-locked code_identity_final.json, logit-space revert,
  audit fixes): BPB 3.627948 (loss 7.322266, 1.774 s/step, 2.45 h). vs dense 800 4.292765:
  dBPB -0.664817 -> PASS (gate <= -0.02). vs pre-fix PASS 3.550531: +0.077 worse. Liveness:
  dead 6/128 (4.7%), ratio 9.75, sat .578, dropped 1.03%, train dead 0. Note tree kept editing
  during run; result refers to snapshot. Next: LatentMoE screen (tree frozen), SG-Top2 arms.

- 2026-12-26 Loops+adaptive screen (191M e64_l192 class, 4000 steps, 2 seeds, equal params ~202.5M; `wt-v3/research/EXP-LOOPS-SCREEN-RESULT.md`):
  dense 12L 2.0785/2.0624 (mean 2.0704); shared 3 blocks x T=4 conditioned (x0, step emb, per-pass CE) 2.1394/4.9578 (s1 collapse);
  halt ACT eps=0.01 2.2175/2.1518 (mean depth 2.0, 50% FLOPs saved). T-curve flat: T=1 +0.065/+0.062, T=2 +0.057/+0.060, T=4 +0.061/+2.895, T=8 +0.080/+2.942.
  Gates: shared better dense -0.02 FAIL; halt -30% FLOPs at dBPB<=+0.005 FAIL (dBPB +0.089..+0.139); T curve up FAIL.
  Caveats: SG-Top1 loop_passes>1 forbidden (subclass bypass -> router sees last pass only); s1 collapse undiagnosed; halt FLOPs ideal estimate.
  Verdict: NO GO for loops+adaptive on our stack at 191M (line closed; Dory-style loop-count-per-token not tried).

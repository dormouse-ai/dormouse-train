# FUND-extreme-moe — top-1 extreme sparsity (E=64..256, shared expert, tiny routed FFN)

2026-12-18, researcher F09. Read-only synthesis; no code edits, no GPU, no git.
Tags: **[MEASURED]** local anchor, **[ESTIMATE]** arithmetic/projection, **[PAPER]** primary literature (arXiv abstract fetched; table details marked "repo-cited" where not re-verified), **[DESIGN]** proposal.

## 0. Verdict up front

- **3B target:** extreme top-1 MoE is the strongest capacity-per-FLOP lever: e.g. E=256, shared F_s=512, routed F_e=192 -> 2.925B total / 105.3M active (3.6%), ~21-24x nominal 6N cut vs dense 3B, staged-feasible <=8.5 GiB/stage. [ESTIMATE]
- **650M target:** "2-4% active" is **arithmetically impossible**: non-FFN + embed is 59.8M params = 9.2% of 650M (6.6% of 0.9B), before any FFN. Realistic 650M extreme MoE is **12.5-13% active**, 7.7-8.0x 6N cut (5.9-6.8x with core), fits ~10.1 GiB. [MEASURED base + ESTIMATE]
- **Quality:** unproven. Local live MoE evidence is negative; papers support 2-7x compute-equivalent gains but mostly at larger total params/budgets. Top-1 needs a non-renormalized gate or it is inert (measured k=1 grad ~0). Decisive 650M pilot ~25-45 GPU-h below. [MEASURED + PAPER + ESTIMATE]

## 1. Thesis paragraph

At fixed VRAM, the scarce resource is active FLOPs, not parameter count. An extreme fine-grained MoE with top-1 routing, one always-on shared expert, E=64..256 routed experts and a small routed width F_e can store a dense-like FFN budget as many tiny experts while executing only the shared expert plus one routed expert per token. At 3B total this gives 2-4% active params and cuts nominal 6N by ~20x; at 650M total the same construction gives 12-13% active and a 6-8x nominal cut because attention+embed (59.8M) and the shared expert are an irreducible floor. The bet is that routing specialization plus the token multiplier at isoFLOPs converts those FLOP savings into lower held-out BPB than a dense 650M model, and that the same active path at 3B total buys 4.5x capacity per FLOP. The bet is not free: top-1 with renormalized softmax has identically zero router gradient, load balance at E=64..256 is noisy, small per-expert GEMMs may erase wall-clock gains, and at fixed 650M total sparsity adds routing capacity but not total capacity. The pilot below tests the 650M quality-per-FLOP claim before any 3B spend.

## 2. Arithmetic: shapes vs 16 GB, active GFLOP/token, expected BPB

### 2.1 Measured anchors and formulas

- Current 650M point [MEASURED]: 649,638,543 params; 15L d=1280, heads 20, 2:1 KDA:GQA, d_ffn=5120, experts=1 top-1 shared=1; block.mlp = 589,843,298 params = **90.80%**; nominal 6N = 3.8978 GFLOP/tok, with core 4.00-4.10 GFLOP/tok; heldout BPB **3.8689 @3999 steps / 32.77M tokens**; 0.8957 s/step = **9146 tok/s**; peak **10.067 GiB**; 4000 steps = 0.994 GPU-h.
- Memory accounting [MEASURED + ESTIMATE]: static 7 B/param per brief = 4.235 GiB at 649.6M (measured as-configured incl. EMA = 8 B/param: weights bf16 2 + grads bf16 2 + Adam8bit 2 + EMA 2); measured activation/workspace residual = 5.832 GiB. Linear ceiling at 14.9 GiB usable = ~0.96B total; constant-activation safe budget <=0.90B (0.90B -> 5.87 GiB static at 7 B/p + 5.83 = 11.70 GiB). At 8 B/p 650M still fits (~4.88 GiB static + 5.83 = 10.71 GiB peak estimate). [MEASURED anchors, ESTIMATE projection]
- Parameter formula (validated against 649,638,543 exact): `N_total = 59.795M + 57,600*(F_s + E*F_e) + 19,200*E`; `N_active = 59.795M + 57,600*(F_s + k*F_e) + 19,200*E` (plus ~100 scales/norms; negligible). 59.795M = attention 55.397M + factored embed 4.359M + norms 0.040M. [MEASURED base, ESTIMATE shapes]
- Active floor: `N_active/N_total >= 59.795M/N_total`. Thus 650M floor 9.2%, 0.9B floor 6.6%, 3B floor 2.0%. **2-4% active exists only at >=~1.5-3B total.** [ESTIMATE]

### 2.2 Candidate shapes (top-1, shared expert, fixed 650M total sweep + 3B target)

| arm / shape (E,k,F_s,F_e) | N_total | N_active (frac) | nominal GFLOP/tok (6N_act + core 0.10-0.20) | 6N cut | peak GiB estimate |
|---|---:|---:|---:|---:|---:|
| current dense ffn2 (1,1,5120,5120) | 649.64M [MEASURED] | 649.64M (100%) | 4.00-4.10 [MEASURED/EST] | 1.0x | 10.067 [MEASURED] |
| **A: E64** (64,1,256,156) | 650.85M [EST] | 84.76M (13.0%) | 0.61-0.71 | 7.7x (6.1-6.7x w/core) | ~10.1 [EST] |
| **B: E128 primary** (128,1,256,78) | 652.08M [EST] | 81.49M (12.5%) | 0.59-0.69 | 8.0x (5.9-6.8x w/core) | ~10.1 [EST] |
| **C: E256 aggressive** (256,1,256,39) | 654.53M [EST] | 81.70M (12.5%) | 0.59-0.69 | 8.0x (5.9-6.8x w/core) | ~10.1 [EST] |
| D: no-shared ablation (256,1,0,40) | 654.53M [EST] | 67.01M (10.2%) | 0.50-0.60 | 9.8x | ~10.1 [EST] |
| **3B target** (256,1,512,192) | 2,925.36M [EST] | 105.26M (3.6%) | 0.73-0.83 | 27.8x 6N (~21-24x w/core) | 24.9 monolithic FAIL; staged <=8.5/stage [EST per RESEARCH50] |

- All 650M shapes fit: static 7 B/p = 4.24-4.27 GiB; plus baseline 5.83 GiB activation ceiling = 10.07-10.10 GiB, ~4.8 GiB under 14.9 GiB. Actual activation likely lower because active FFN width is 295-412 vs 10,240, but dispatch/workspace overhead is unmeasured; Stage 1 measures. 3B monolithic 19.1 GiB static + 5.83 = 24.9 GiB > 14.9 GiB, so staged B/C is mandatory (RESEARCH50-staged-moe); staging saves VRAM, **not FLOPs**. [ESTIMATE/DESIGN]
- Shape choice: hold total ~650M, F_s=256, sweep E=64/128/256 (F_e=(10240-F_s)/E = 156/78/39), isolating granularity. E=128 is primary (middle, 64 tok/expert/step/layer); E=64 is easiest dispatch/GEMM; E=256 is most aggressive/dead-expert-prone. [DESIGN]

### 2.3 IsoFLOP map and expected BPB effect

- Dense 4000 steps × 8192 = 32.77M tokens = **1.31-1.34e17** nominal FLOPs. At equal nominal FLOPs (core 0.15 GFLOP/tok central): E64 -> ~201M tokens / ~24.6k steps; E128 -> ~208M tokens / ~25.3k steps; E256 -> ~207M tokens / ~25.3k steps, i.e. **~6.0-6.8x more tokens** than dense. [ESTIMATE]
- Evidence [MEASURED]: dense baseline 3.8689 BPB @3999/32.77M; local MoE history negative — 191M 16-expert top-2 gave -0.0011 BPB at 1.5-2x wall (`ROUTER-INERT.md`), 191M 1+1 MoE lost to widened dense by +0.4975 BPB (`MOE-VS-DELTA.md`); Stage0 CPU probe PASS (15/15 router grad >0, 0/480 dead experts at E32 k8 shared512/routed256 d768, init random only). [MEASURED, with instrument caveats]
- Evidence [PAPER]: Switch top-1 up to 7x (T5-Base/Large) and 4x (T5-XXL) pretraining speedup at same compute; DeepSeekMoE 2B matches GShard 2.9B with 1.5x expert params+compute, 16B matches LLaMA2 7B at ~40% compute; Expert Choice >2x convergence vs top-1/top-2 same compute; fine-grained scaling says MoE beats dense, gap widens with scale, expert=dense width almost never optimal (fit range >=2.95e18 FLOPs vs our 1.3e17). [PAPER, details in §3]
- Expected effect [ESTIMATE, deliberately wide]: at 650M fixed total, extreme sparsity adds **no total capacity** vs dense; it trades active width for ~6x tokens at isoFLOP. Point estimate isoFLOP ΔBPB = **-0.05 to +0.05** (neutral, high variance); equal-token (same 32.77M) ΔBPB likely **+0.1 to +0.5 worse** because active path is 8x smaller. A literature-style 2x compute-equivalent transfer would imply a real isoFLOP win (roughly -0.05 or better), but our budget is below the fitted ranges and local live MoE has never won; hence this is a hypothesis, not a forecast. [ESTIMATE]
- Wall honesty [ESTIMATE]: current step 0.895 s; measured peak GEMM floor ~0.315 s and non-GEMM/inefficiency residual ~0.48-0.55 s; FFN is 90.8% of GEMM work, so 6-8x FFN FLOP cut may yield only ~1.2-2x per-token wall speedup unless non-GEMM and dispatch shrink too. Eager dropless over 64-256 experts adds launch/gather cost; 30-step timing probe is mandatory. Budget worst-case at 0.895 s/step. [MEASURED anchors + ESTIMATE]

## 3. Primary literature (real citations; uncertainty marked)

All arXiv abstract pages fetched 2026-12-18; "repo-cited" means a specific number appears in `RESEARCH50-moe-revolution.md` but was not re-derived from the paper here.

| Source | Verified claim (abstract) | Relevance / uncertainty |
|---|---|---|
| **Switch Transformer** — Fedus, Zoph, Shazeer, JMLR 2022, arXiv:2101.03961 [PAPER] | Top-1 routing; up to **7x** pretraining speedup vs T5-Base/Large at same compute, 4x vs T5-XXL; models up to trillion params, bfloat16. | Direct top-1 precedent; uses router-probability gate weight and capacity/stability machinery; not our tiny expert width or 650M FP4/ternary setup. |
| **DeepSeekMoE** — Dai et al., ACL 2024, arXiv:2401.06066 [PAPER] | Fine-grained expert segmentation (mN experts, mK active) + shared-expert isolation; 2B matches GShard 2.9B (1.5x expert params+compute); 16B matches LLaMA2 7B with ~40% compute; 145B comparable to DeepSeek 67B with 28.5% (maybe 18.2%) compute. | Main positive case for small experts + always-on shared expert; uses top-k>1 and much larger compute; shared ablation Pile 1.808->2.414 repo-cited not re-verified. |
| **Expert Choice Routing** — Zhou et al., 2022, arXiv:2202.09368 [PAPER] | Experts select top-k tokens with fixed bucket size; **>2x** convergence speedup vs Switch top-1 and GShard top-2 at same compute; variable experts per token. | Strongest balance/fixed-shape routing alternative; not token-choice top-1 (some tokens get 0 or >1 experts), so not the primary arm; fallback if top-1 balance/dispatch fails. |
| **Auxiliary-Loss-Free Load Balancing** — Wang et al., 2024, arXiv:2408.15664 [PAPER] | Expert-wise bias applied to scores before top-k selection, updated from recent load; no interference gradients; up to **3B params / 200B tokens**, better performance and balance than aux-loss. | Validates bias routing at our 3B scale; uses top-k and sign-step? Specific sign-step and gamma details repo-cited (V3 report) not re-read in abstract; our builder currently uses proportional step. |
| **DeepSeek-V3** — DeepSeek-AI, arXiv:2412.19437 [PAPER] | 671B total / 37B active (5.5%), 14.8T tokens, aux-loss-free balancing. | Existence proof of extreme sparsity + shared + bias; top-8 sigmoid, 1 shared; exact ablation BPB and gamma=0.001 repo-cited, not re-verified. |
| **Fine-grained scaling laws** — Krajewski et al., ICML 2024, arXiv:2402.07871 [PAPER] | Introduces granularity; MoE consistently beats dense; efficiency gap widens with scale; expert size = dense FFN almost never optimal. | Supports tiny F_e; specific optimal G=8..32 and 20x at 1e20 FLOPs repo-cited, not re-verified; fit range starts >=2.95e18 FLOPs, ~20x above pilot. |
| **Parameters vs FLOPs** — Abnar et al., 2025, arXiv:2501.12370 [PAPER] | Optimal sparsity depends on parameter/FLOP constraints; tested sparsity range (repo: 0-98%) and optimal sparsity improves efficiency/performance. | 650M shapes at 87.5% inactive, 3B at 96.4% (near 98% edge); reasoning-task caution repo-cited, not verified in abstract. |
| **OLMoE** — Muennighoff et al., ICLR 2025, arXiv:2409.02060 [PAPER] | 7B total / 1B active, 5T tokens, fully open; strong at active-param size. | Contradiction on shared expert: repo-cited ablations say shared slightly hurts at 32/top-4 and 8x1->32x4 adds ~10% HellaSwag/MMLU (not re-verified); our design keeps shared, no-shared arm D is the counter-test. |
| **MoE-DisCo** — Ye, Cheng, Zhang, Zhang, 2026, arXiv:2601.06857 [PAPER] | Staged clustering: decompose into shared-backbone + one-expert submodels, train independently on data clusters, integrate and short global fine-tune; matches/surpasses full training; **47.6-69.5%** cost cut on Qwen1.5-MoE-2.7B and Llama-MoE-3.5B. | Relevant to staged 3B path, not the 650M pilot; very recent preprint, not replicated. **Correction:** repo `RESEARCH50-staged-moe.md` cites 2601.06855, which resolves to an unrelated physics paper (elastic-wave tunneling); use 2601.06857. |

## 4. NEW mechanism: SG-Top1 + invariants + external verifier

### 4.1 Mechanism — SG-Top1 (Sigmoid-Gated Top-1, shared residual) [DESIGN]

Per MoE layer, with router logits `s = W_r x` (no bias in the weight path), selection bias `b`, gate `g = sigmoid(s_j)` (raw, bias-free, **not renormalized**):

```
j(x) = argmax_i (s_i(x) + b_i)
y    = x + shared_FFN(x) + g(x) * E_j(x)
b_i <- clamp(b_i + eta * sign(1/E - load_i), -1, 1)    # sign-step (V3-style), eta=0.001
```

Why this is the needed new piece: the repo's current top-k renormalizes selected weights, so top-1 weight is identically 1.0 and router gradient is exactly 0 (measured E=8 k=1 grad 1.05e-12); the V3 bias-free-weights fix only helps k>=2. SG-Top1 uses an unnormalized O(1) gate (sigmoid(0)=0.5 at init) so the chosen expert receives gradient through g, and the always-on shared expert carries common features while the routed top-1 adds specialization. Sigmoid gating and bias selection are V3 primitives; the new combination/proof here is top-1 adaptation for this builder + calibrated bias controller. Existing proportional bias update `0.001*(1/E-load)` moves a dead expert only 3.9e-6/step at E=256 (~0.10 over 25k steps); sign-step or E-scaled/EMA-load update is required, otherwise dead-expert rescue is too slow. Gate alternatives: Switch-style full-softmax p_top1 (all-logit gradient, but O(1/E) magnitude at E=256) and no-shared arm D are secondary diagnostics, not the primary pilot variable. Expert-choice routing is the fallback only if token-choice balance or dispatch fails; keep one variable for the decisive run. [DESIGN, based on MEASURED inertness + PAPER V3]

### 4.2 Routing-liveness invariants (all layers; violation voids BPB) [DESIGN]

| ID | Invariant | Threshold / measurement |
|---|---|---|
| L1 | Config/topology: E>=64, k=1, F_s>0, F_e>0, top1 gate=sigmoid or prob (never renorm) | validator refusal; E=1/k=1 and renorm top-1 named non-MoE |
| L2 | Router gradient live: `router.weight.grad` finite and nnz>0, plus per-expert row coverage | 15/15 layers at step 0 and every eval; chosen-row grad>0; experts with any nonzero row grad >=80% over eval batch |
| L3 | Output sensitivity: randomizing router weights or permuting logits changes output | maxdiff>0 on held batch; exact inverse of inertness test |
| L4 | Gate liveness: `std(g)>0.01`; gate not saturated | fraction g in [0.05,0.95] >0.5 at eval; report mean/std |
| L5 | Load balance: dead experts (hits <0.2x mean) <=20%; max load <=3x mean after warmup (step>=500-equiv); hit entropy H/log E reported | per layer over eval window; no layer collapses to <=k experts |
| L6 | Bias controller alive: bias norm>0, saturation at clamp <=10%, dead-expert bias moves toward rescue | per layer; sign-step/rescaled step verified |
| L7 | Counter agreement: sum(expert_hits)==moe_route==tokens*k per layer; dropped==0; nonfinite==0 | journal/checkpoint audit; missing counter = UNMEASURED |
| L8 | Fit/specialization: peak VRAM <=14.9 GiB; total <=0.90B safe; expert outputs not identical copies (mean pairwise cosine <0.99 on heldout) | measured peak and output probe; G-FIT gate |

### 4.3 External verifier — `verify/extreme_moe_check.py` (new, read-only audit) [DESIGN]

Standalone verifier (pattern of `verify/sparse_mass_oracle.py`; JSON rows; exit 2 on fail; no golden hashes, analytic/negative anchors):

1. **Selftests before trust:** float64 finite-difference check of router gradient vs autograd (<1e-5) on a tiny E=4,d=8 SG-Top1 block; analytic uniform-router hits and one-hot expert/gate output; expert permutation equivariance bit-identical; negative controls E=1/k=1 and E=8/k=1 renorm must **FAIL** L1/L2 (proves checker can detect dead routers).
2. **Param/FLOP anchor:** meta-build total/active counts vs the formulas in §2.1 within 0.1%; includes body and +embed/head conventions; computes 6*N_active + core and flags any claim using 6N alone as executed FLOPs.
3. **Checkpoint/batch audit:** per-layer `{grad_norm, grad_nnz, row_grad_cov, gate_mean, gate_std, gate_sat_frac, dead_frac, load_max_ratio, entropy_norm, bias_l2, bias_sat_frac, hits_sum, route_counter, dropped, sensitivity_maxdiff}`; exit 2 on any L2-L7 failure.
4. **Journal audit:** `sum(expert_hits)==moe_route==tokens*k` for every layer and eval step, dropped=0, nonfinite=0, router zero-grad layers=0; missing counter fails as MissingReport, never pass.
5. **Eval contract:** BPB requires fixed heldout manifest (`tokens`, `bytes_per_token`), `eval_batches>=16`, seed list, denominator printed; no denominator = invalid. Positive checkpoint rows are accepted only if the negative controls and finite-difference anchor pass in the same run.

## 5. Decisive cheap experiment on our card (<=50 GPU-h)

### 5.1 Stages and budget [ESTIMATE; worst-case assumes 0.895 s/step]

| stage | arms / steps | GPU-h worst | purpose |
|---|---|---:|---|
| S0 CPU (0 GPU-h) | meta-build A/B/C/D + dense; verifier selftests; SG-Top1 float64 grad probe; config refusals; 30-step dry-run | 0 | blocks GPU spend; verify formulas, liveness, negative controls |
| S1 timing/liveness | primary B E128, 30-100 steps, eager dropless, seed 7; measure step_s, peak, L1-L8, dropped | 0.03-0.1 | if step_s >1.25 s, stop and fix dispatch/graph before quality spend |
| S2 screen (800-step-equiv, seed 7) | dense 800 steps (~0.20 h); A/B/C at equal nominal FLOPs ~4.8-5.4k steps each (~1.2-1.35 h each) | ~4.3 | fail-fast: if all MoE > dense+0.05 BPB with L1-L8 pass, kill before extension |
| S3 decisive (4000-equiv, 2 seeds) | dense 4000 steps seed7+8 (~2.0 h); best MoE shape 24.6-25.3k steps x2 (~12.6 h); iso-token MoE 4000 steps (~1.0 h); optional 2nd MoE shape seed7 (~6.3 h) | ~22 (<=45 with margin) | pre-registered adoption/kill gate; 2 seeds for >=0.02 claims |
| S4 (only if pass) | staged 3B E256/Fs512/Fe189 (2.88B/105M/3.6%) <=8.5 GiB/stage, not counted here | separate | requires downstream/reasoning check and new stage budget |

Total decisive program <=**~27 GPU-h expected, <=50 GPU-h cap**; all runs use same data order/seed/eval manifest as dense baseline, `eval_batches>=16`. Stage 3 can reuse dense baseline only if rerun in same window; budget includes paired dense rerun. [ESTIMATE/DESIGN]

### 5.2 Pre-registered gates

- **G-LIVE:** all L1-L8 pass step 0 + final + verifier negative controls. Fail = instrument bug; BPB invalid; fix and rerun, not architecture rejection.
- **G-FIT:** measured peak <=14.9 GiB at 8192 tok/step; total <=0.90B safe; dropped=0. Fail = shape/dispatch failure.
- **G-BPB (primary):** at 4000-step-equiv isoFLOP, same manifest, 2 seeds (paired same-window dense): **adopt iff MoE BPB <= dense +0.01**; **quality-per-FLOP win confirmed iff <= dense -0.05**; **reject iff > dense +0.03** with liveness pass. 2 seeds or measured noise floor required for any claim near 0.02.
- **G-SPEED (diagnostic, not architecture kill):** report step_s, achieved TFLOP/s, isoFLOP wall ratio; runtime win requires measured wall speedup >=1.25x per token at equal quality; otherwise claim only nominal FLOP cut. If step_s >1.25s at S1, stop for dispatch fix (capacity/expert-choice/grouped GEMM), do not spend S3.
- **G-TOKEN (diagnostic):** iso-token 4000-step MoE vs dense. If ΔBPB >+0.15, report the win (if any) as a token-multiplier/nominal-FLOP result, not "smarter per parameter"; do not extrapolate to 3B without capacity evidence.
- **G-REASON:** if a downstream/reasoning spot-check harness exists, MoE must not be >2 points worse than dense at equal BPB (Abnar caution); if not available, cap public claims to BPB and make this a blocker before 3B spend.
- **G-3B:** 3B staged only after G-BPB confirmed/adopt + G-LIVE/FIT/SPEED + G-REASON plan; never before the 650M pilot.

### 5.3 Kill criterion

- Liveness fails: no architecture verdict; fix instrument and rerun S0/S1 (one retry with new evidence).
- Both seeds at 4000-equiv, liveness passing, best extreme top-1 MoE BPB **> dense +0.03**: **kill extreme top-1 MoE at 650M** in this ternary/nvfp4 regime; close the thesis at this scale; no 3B staged spend.
- Memory >14.9 GiB or dropped>0 at S1: shape/dispatch fail; fix before any quality claim (do not call it a quality loss).
- IsoFLOP win but wall <1.2x and iso-token >+0.15: report as nominal-FLOP curiosity only; do not call it "FLOPs-cheapest smartest model" without wall/downstream win or 3B capacity test.

## 6. Falsification

1. **Arithmetic falsifier:** any claim of 2-4% active params at 650M total is false unless attention+embed (59.8M) are excluded or total is inflated; 650M floor is 9.2%, 0.9B floor 6.6%, 3B floor 2.0%. Our 650M shapes are 12.5-13.0% active; only 3B reaches 3.6%.
2. **Quality falsifier:** live SG-Top1 + balanced routing + equal nominal FLOPs, yet MoE BPB > dense +0.03 at 4000-equiv -> "equal quality at 6-8x FLOP cut" is false at 650M; papers' gains do not transfer to fixed 650M total.
3. **Liveness falsifier:** gate grad ~0 / dead >20% / bias controller cannot rescue -> top-1 mechanism is not live; any BPB is uninterpretable and the design fails before quality.
4. **Wall falsifier:** nominal 6-8x FLOP cut yields <1.2x wall speedup and only neutral isoFLOP BPB -> FLOP cut is bookkeeping, not quality per wall-second; engine/kernel work is required.
5. **Capacity falsifier:** iso-token MoE much worse and isoFLOP gain only from 6x tokens -> at 650M extreme sparsity is a token-multiplier, not more capability per param; 3B staged remains untested until pilot passes.
6. **Literature-transfer falsifier:** if positive paper wins require top-k>=4/expert-choice or budgets >=1e18 FLOPs, then top-1 tiny experts at 1.3e17 FLOPs should lose; the pilot distinguishes this from a real isoFLOP gain.

## 7. Honest verdict

Thesis is **half-right and scaled wrong**. The 2-4% active / 4-20x cut claim is arithmetically sound only near 3B total (3.6% active, ~21-24x nominal cut), where staged training fits 16 GB at <=8.5 GiB/stage and the capacity-per-FLOP bet is real. At 650M total, extreme top-1 MoE is still the biggest FLOP lever—12.5-13% active, ~8x 6N cut, ~10.1 GiB peak estimate—but it does not add total capacity over dense 650M; it trades active width for ~6x tokens at isoFLOP, and every local live MoE measurement so far is negative. Top-1 is only viable with a non-renormalized probability/sigmoid gate, a calibrated bias controller (sign-step or E-scaled), and the routing-liveness verifier; otherwise the router is inert. The decisive 650M pilot costs ~27 GPU-h expected (<=50 cap) and cleanly falsifies if BPB > dense +0.03 at 4000-equiv with liveness passing. Do not launch 3B staged before that gate passes.

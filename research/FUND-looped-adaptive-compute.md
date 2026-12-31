# FUND-looped-adaptive-compute

Researcher F07, 2026-12-18. Read-only audit; one file written. Tags: **MEASURED** = local file/journal or point supplied in the brief; **ESTIMATE** = arithmetic from measured inputs; **PAPER** = primary claim, not replicated here; **DESIGN** = untested proposal.

## 1. Thesis

Adaptive and looped compute is a storage-to-compute trade plus a test-time allocation policy, not a free multiplier of parameters or FLOPs. Uniform weight-tied loops are worth roughly 1.3x to 1.9x effective compute at 1.5x to 2.5x real compute in the best published claims, and local loop attempts without prelude reinjection, attention residuals, zero-init gated messaging and per-pass utility were flat or negative. Adaptive depth can give hard tokens 10x or more passes at fixed parameter count, but average compute pays for every pass: 10x compute on 10% of tokens costs about 1.9x average, and 10^4x on 1% costs about 101x average. The defensible strong claim is per-token inference allocation, not a 10x to 10^4x training multiplier. The compute-optimal response to our Phase 0 evidence is a coda-once middle loop on AttnRes, a zero-init message gate, fixed-pass uniform per-pass utility, and an external counterfactual depth quota that never puts a price term on the backbone loss.

## 2. Arithmetic

### 2.1 Parameters saved vs FLOPs spent

Geometry [MEASURED, `SPEED-FLOPS-LEDGER-2026-12-18.md` and `CHEAPEST-FLOPS-PROGRAM.md`]: 649.64M params, 15 layers of 10 KDA plus 5 GQA, d1280, d_ffn 5120, 2:1 KDA:GQA, ternary+nvfp4; 43.06M params per stored layer; plain P1 = 15 layer applications, nominal `F_arch` 4.00-4.10 GFLOP/token, executed matmul 5.49 GFLOP/token, 0.895 s/step at 8192 tokens, 3.8689 BPB at step 3999 over 32.77M tokens.

| form | stored params | applications/token | F_arch GFLOP/token | isoFLOP tokens | BPB evidence |
|---|---:|---:|---:|---:|---|
| plain P1, 15L | 649.6M | 15 | 4.00-4.10 | 32.77M | 3.8689@3999 [MEASURED] |
| P1 + AttnRes, arm a2 | 654.9M, +0.8% | 15 | +0.8% | same | 3.8544@1749 vs plain 4.1583@1749 [MEASURED, single seed, live] |
| loop P2, 4 prelude / 8 shared / 3 coda once | ~654.8M | 23, +53% | ~6.2 [ESTIMATE] | 21.4M, 2609 steps | pending |
| loop P3, same partition | ~654.8M | 31, +107% | ~8.4 [ESTIMATE] | 15.9M, 1935 steps | pending |
| Phase 0 configs b/c/d, coda rerun per pass | ~654.8M | 26 / 37, +73% / +147% | ~7.0 / ~10.0 [ESTIMATE] | 18.9M / 13.3M, 2307 / 1621 steps | pending |
| equal-applications non-loop twins | ~994M at P2, ~1.34B at P3 | 23 / 31 | same per application | same | not fit 16 GB at 16.6 B/param [ESTIMATE] |

The loop saves 34% stored params at P2 and 51% at P3 versus distinct-layer twins with the same applications, but costs the same FLOPs per token at those applications. It buys depth under a 16 GB VRAM ceiling, not FLOPs. At isoFLOP the loop gets fewer tokens: P2 trades 32.77M tokens for 21.4M at 23 applications, P3 for 15.9M at 31. Under the spec partition one extra pass costs 8/15 = 0.533 of a P1 pass; in the current per-pass-coda configs it costs 11/15 = 0.733. Phase 0 G-pay compares loop arms with a plain 15L arm given 1.53x to 2.07x more tokens; it measures token efficiency, not effective-parameter gain against a deeper twin. At read time b/c/d journals held only the Dec 16 graph-OOM logs and a2 was still running at ~1.30 s/step; no loop outcome is claimed.

### 2.2 Quality per FLOP

AttnRes arm a2 is the largest measured quality-per-FLOP signal at 650M: -0.304 BPB at the same 14.33M tokens, for +0.8% params and +22-23% step time [MEASURED, single seed]. That is a naive -0.014 BPB per +1% step over this window. Against plain final 3.8689@3999, a2 at 3.8544@1749 is already 0.015 BPB lower with 2.29x fewer tokens and roughly 1.6-1.9x less wall. It is not converged: the plain curve is non-monotone around step 1749 and a2 has not finished 4000 steps or a second seed. Treat AttnRes as a provisional -0.30 BPB lever, not a settled compute multiplier.

Local loop evidence is negative on quality per extra FLOP. LOOP-H proto failed its flatness gate by +0.0358 bits R32-R3 against a 0.02 limit; FERN-anchor proto improved levels and RMS but failed the same gate by +0.0283; the production loop form lost to DEEP at equal applications by +0.188 BPB journal / +0.372 BPB checkpoint-reproducible; its pass curve degraded from 1.94 BPB at P2 to 5.87 BPB at P32 while state RMS grew 4.4 to 120.7 and two-input cosine converged to 0.9988 [MEASURED, `FERN-LOOP-SPEC.md`, `LOOP-REALTEXT.md`]. Priced adaptive halting exited at pass 1 for 100% of tokens at 300 steps [MEASURED, `ADAPTIVE-LOOP.md`]. None of these paid compute per unit BPB.

Published numbers also fail to show 10x. FERN 125M at 2B tokens reports NLL 3.673 at T1 to 3.651 at T4, -0.022 nats for 4x core compute, then delta_T4_to_64 = 0.0000 and delta at T=32768 = -0.0003 nats; 99% of web tokens settle by T4 [PAPER, self-reported repository preprint]. That is numerical flatness, not a quality multiplier. Its synthetic serial task gains +51.6 pp on S4 and +28.1 pp on D4 at unseen length [PAPER], which shows where extra depth can matter: algorithmic composition, not average web NLL. The iso-depth scaling law fits recurrence-equivalence exponent phi = 0.46: one recurrence is worth 0.46 of a unique block, and at r=4 a 410M looped model matches a 580M non-looped model while costing like a 1B non-looped one [PAPER, arXiv:2604.21106]. Effective depth scales as r^0.46 while compute scales as r: reaching 10x effective depth needs r around 10^(1/0.46) = 150 passes, and 10^4x needs r around 5e8 passes, both worse than buying unique parameters or tokens at the margin. Training-time fixed-parameter loops cannot deliver 10x to 10^4x.

| source | claim | effective multiplier | caveat |
|---|---|---|---|
| Inkling 2 Mini [PAPER, vendor] | middle 12 of 24 layers looped 3x; middle loop 1.51-1.91x compute-equivalent at step 2000, last loop 1.24-1.36x; non-loop cost 7.5% less to train, loop >50% more compute-efficient; variable loop no-CoT horizon 16 s at 1 pass to 37 s at 3, serial reasoning improving to 10 passes; factual QA invariant | ~1.5-1.9x compute at step 2000; ~1.3-1.4x for last-layer loop | vendor ladder, 3 evals, no independent replication; serial reasoning not knowledge |
| GLM-5.4 [PAPER, vendor docs] | 28 shared layers of GLM-5 base x2 after continued training; from-scratch looping still lags unshared at equal pretraining compute; 30B iso-param ablation at +~10% training compute gains math/science/long-context, output length -10-14%; per-token write gates, hybrid KV, index reuse; adaptive compute named future work | vendor claims 2T-3T-class intelligence for 750B base, not a controlled loss ratio | continued training from pretrained base; no pretrain BPB or public weights/config |
| Kimi AttnRes [PAPER] | softmax depth attention over block sums replaces unit residual accumulation; 48B total / 3B active, 1.4T tokens, improves all downstream tasks; MSAR abstract reports 1.35x iso-loss compute speedup for AttnRes and 1.58x for MSAR at 18B/28B MoE | ~1.35x iso-loss from AttnRes at 18-28B MoE [PAPER] | not our scale; no BPB delta in abstract |
| MoR [PAPER, arXiv:2507.10524 Table 3] | at 16.5e18 training FLOPs, 167M MoR-2 with 27B tokens gets NLL 2.7511 vs 315M vanilla with 20B tokens 2.7824; fixed recursive 167M r2 gets 2.8079 | 1.89x fewer parameters at equal FLOPs, from routing plus 1.35x more tokens | adaptive sparsity plus token allocation, not uniform loop; only equal-FLOP loss win in the survey |
| Ouro / Huginn [PAPER] | Ouro 1.4B/2.6B matches up to 12B benchmark models after 7.7T tokens; Huginn 3.5B reaches reasoning loads equivalent to 50B params | benchmark reasoning gains; up to 8.6x and 14x parameter-load claims | no equal-FLOP held-out LM loss; latent reasoning vs knowledge capacity |

### 2.3 Per-token adaptive compute budget on the card

For a batch in which a fraction q of tokens gets budget M_hard and the rest run P1, average compute multiplier is M_avg = 1 + q(M_hard - 1), so M_hard = 1 + (M_avg - 1)/q [ESTIMATE]. Extra loop passes per hard token are (M_hard - 1) * 15/8 for the coda-once 8-layer loop, or * 15/11 for the current per-pass-coda config.

| average budget M_avg | M_hard at q=25% | M_hard at q=10% | M_hard at q=1% |
|---:|---:|---:|---:|
| 1.5x | 3.0x | 6.0x | 51x |
| 2.0x | 5.0x | 11x | 101x |
| 5.0x | 17x | 41x | 401x |
| 10x | 37x | 91x | 901x |

Reaching 10x on all tokens costs 10x average. Reaching 10^4x on 1% of tokens costs 101x average; on 10% of tokens it costs 1001x average. At fixed hardware time the average multiplier cannot exceed 1; allocation only reallocates from easy to hard tokens. On our card the training step anchor is 0.895 s/step at 8192 tokens for 15 applications [MEASURED]; proportional estimates are 1.34 s at 1.5x, 1.79 s at 2x, 4.48 s at 5x and 8.95 s at 10x average budget [ESTIMATE, ignores AttnRes kernel overhead]. For inference, forward matmul is 1.37 GFLOP/token [MEASURED, ledger]; the 483 TFLOP/s fp4 peak gives a 2.8 us/token full-pass floor, and 5-25% effective MFU gives 11-57 us/token, 17-91k tokens/s aggregate [ESTIMATE]. Batch-1 decode is weight-streaming bound: 0.32-0.65 GB per full pass at 0.5-1 B/param over 729 GB/s is 0.45-0.89 ms/token per pass, with an extra 8-layer pass adding 0.24-0.47 ms/token [ESTIMATE]. No 650M GPU inference measurement exists in the repo; the old 400M graph decode figure is 241.8 tokens/s batch 1. Any adaptive controller must budget executed passes and KV/bank traffic, not nominal pass counts.

## 3. Primary literature

1. Thinking Machines Lab, "Introducing Inkling 2 Mini", Nov 20 2026, https://thinkingmachines.ai/news/inkling-2-mini [PAPER, fetched]. Middle-loop, AttnRes, zero-init message gate, variable-loop monitorability.
2. Lee et al., "Interpreting Inkling 2 Mini", Goodfire, Nov 20 2026, https://www.goodfire.com/research/interpreting-inkling-2-mini/ [PAPER, fetched]. Exact depth/cross-loop reader and gate formulas; coda-lens works; outlier-coordinate claims correlational.
3. Z.ai, "GLM-5.4: Toward Generalized Coding with Our First Loop Transformer", 2026, https://docs.z.ai/guides/llm/glm-5.4 and https://z.ai/blog/glm-5.4 [PAPER, docs fetched; blog JS shell]. Loop architecture, continued-training admission, 30B ablation.
4. Kimi Team et al., "Attention Residuals", arXiv:2603.15031, https://arxiv.org/abs/2603.15031 [PAPER, abstract fetched].
5. Qin et al., "Multi-Stream Attention Residuals", arXiv:2610.13630, https://arxiv.org/abs/2610.13630 [PAPER, abstract fetched; AttnRes 1.35x iso-loss claim].
6. Jiajun Xu, "FERN: Eliminating Implicit Clocks in Looped Language Models", https://github.com/kongtou20070406/FERN-Looped-LM [PAPER, repository README/preprint fetched; not on arXiv]. README notes a positional-encoding confound: long-context margin comes mainly from ALiBi, depth flatness holds with bare RoPE.
7. Schwethelm et al., "How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models", arXiv:2604.21106, https://arxiv.org/abs/2604.21106 [PAPER, abstract fetched].
8. Bae et al., "Mixture-of-Recursions", arXiv:2507.10524, https://arxiv.org/abs/2507.10524 [PAPER, abstract and Table 3 fetched].
9. Schwethelm et al., "Depth-adaptive Inference of Looped Language Models via Continuous Depth Batching", arXiv:2608.09444, https://arxiv.org/abs/2608.09444 [PAPER, abstract fetched]. CDB reaches up to 99% of estimated maximum speedup; gains depend on architecture and exit behavior.
10. Pagadala, "When Does Adaptive Halting Win? Selection Rules Matter in Looped Language Models", arXiv:2611.02333, https://arxiv.org/abs/2611.02333 [PAPER, abstract fetched]. Selection rule reverses preference; untrained KL baseline close; OOD budget break; savings estimated from stored traces, not measured wall time.

## 4. New mechanism: Counterfactual Depth Quota

Backbone recipe [DESIGN, grounded in Inkling/GLM and Phase 0]. Use the Phase 0 partition: 4-layer prelude runs once, 8-layer middle core is shared P times, 3-layer coda runs once. Every pass starts from the prelude output; passes 2+ read the previous pass block sums through AttnRes depth attention and a gated message with gamma = 0 at init; keep KDA state reset per pass; run no explicit pass index. Train fixed P=3 with uniform per-pass CE for pass utility. For the compute-optimal variant, score intermediate passes with a tied lightweight readout on the depth mix and run the 3-layer coda only once, saving 3 applications per extra pass versus rerunning the coda for each CE term; keep this savings variant out of the allocator gate so the test stays single-variable.

Allocator: counterfactual depth quota, CDQ [DESIGN]. Freeze the fixed-P backbone. On a document-disjoint calibration split, measure each token's actual marginal gain per extra pass, v_p(t) = CE_{p-1}(t) - CE_p(t), from the per-pass readouts. Fit a small frozen predictor from pass-p-observable features only, such as pass-1 logit entropy, top-1/top-2 margin, AttnRes depth-mix entropy, message norm and state-change norm, to predict v_p(t) per unit FLOP. At inference, an external quota schedule k_p fixes how many active tokens continue at each extra pass; rank active tokens by predicted value and run the top k_p. Tokens that stop leave live loop compute but stay readable in a frozen first-pass evidence bank, as in FERN's hole-free dual-bank idea, or in a fully readable frozen prefix for GQA. The schedule may be adjusted per request budget, but it is never learned and never enters the loss. What is new versus MoR and local router revivals: the value model is fitted post hoc to counterfactual per-token BPB gains from a frozen backbone, not trained jointly against its own top-k self-labels, and no price or balance term competes with CE. Versus Inkling/GLM/AttnRes: those use fixed loops and write gates, not pass-count quotas; GLM names adaptive compute as future work. Versus FERN: FERN uses zero-parameter stability exit; CDQ asks whether learned ranking of measured marginal value beats entropy and random quotas under an exact budget.

Invariants.

- I1, backbone identity: with quota disabled the model is bitwise the fixed-P backbone; predictor and quota have no gradient path into backbone weights.
- I2, budget exactness: executed extra passes per batch equal the pre-registered quota sum exactly; realized mean compute is a function of the quota schedule alone and cannot collapse with training.
- I3, causality: predictor features at pass p depend only on the token prefix and passes 1..p; no labels, no future tokens, no future-pass features; calibration labels never enter inference.
- I4, evidence completeness: every token halted from live compute remains readable in the frozen evidence bank by every later-pass query; coverage is 100% at every pass, with exact measure conservation if dual-bank overlap bias -ln2 is used.
- I5, pass usefulness precondition: on calibration data per-pass CE is strictly decreasing and mean |gamma| > 0.01; otherwise the allocator is void, not a win.
- I6, accounting: per-token applications equal 15 + 8 times executed extra passes for the coda-once partition; loop_fwd, depth_extra, evidence_bank_reads and predictor_calls counters equal analytic expectation.

External verifier [DESIGN]: `verify/cdq_check.py`, pure numpy/torch over checkpoint and fixed held-out batch ids, no engine model imports, JSON verdict and exit 0/1/2. It independently computes per-pass CE and v_p, checks I1-I6, verifies budget equality within 0.5%, runs causality ablations by shuffling future features and labels, checks no-hole attention coverage, compares predictor ranking against random and entropy quotas and an oracle, and verifies counter equality with negative controls. Zero extra counter or missing verifier row voids the run.

## 5. Decisive cheap experiment

Stage 0, CPU-only, 0 GPU-h, can run now without touching GPU0: implement and self-test `verify/cdq_check.py` with negative controls, and extract the fixed-curve accounting table from existing logs. Stage 1, inference-only, after Phase 0 releases GPU0, at most 2 GPU-h and well under 50 GPU-h, no training.

Precondition: at least one Phase 0 loop arm passes G-pay and G-flat with per-pass CE strictly decreasing and exact counters. If none passes, the experiment is VOID and the loop line closes under the existing Phase 0 kill rule; no allocator can create value on a flat pass curve.

Procedure: use the frozen passing Phase 0 checkpoint, preferably arm C or D with P=3. Split held-out documents into calibration, validation and sealed test; keep eval_batches >= 16 and print manifest tokens and bytes_per_token. For each token on fixed batches, record per-pass CE at P=1,2,3 and observable features at each pass. Fit CDQ on calibration, freeze it, select nothing on sealed test. Evaluate at matched mean applications: fixed P1 = 15, fixed P2 = 23, fixed P3 = 31; quota arms at 23 and 31 mean applications, including CDQ, entropy-only, random-quota and oracle-quota.

Pre-registered gate, sealed test, no retuning. Oracle headroom must first be >= 0.02 BPB at 23 or 31 mean applications against the best fixed arm at the same cost; otherwise kill the adaptive line. CDQ passes only if at 23 mean applications it beats fixed P2 by >= 0.02 BPB, or at 31 mean applications it beats fixed P3 by >= 0.02 BPB, and at that point it beats both entropy-only and random-quota by >= 0.01 BPB, with verifier I1-I6 clean and realized budget within 2%. Kill criterion: any precondition or oracle-headroom failure, or CDQ failing the sealed gate, closes adaptive-depth allocation at 650M. Do not retune quota, predictor, or gate. A pass permits only a dynamic-batching wall test and a second seed, not an adoption claim.

## 6. Falsification

- Substrate falsifier: Phase 0 B/C fail G-pay or G-flat, or per-pass CE is not strictly decreasing. Then loops have no measured value at 650M and adaptive depth is void.
- Allocation falsifier: oracle headroom below 0.02 BPB at matched mean applications, or CDQ does not beat entropy-only and random quotas by 0.01 BPB. Then per-token depth allocation is not a meaningful lever at our scale.
- Effective-parameter falsifier: a deeper non-looped twin at isoFLOP matches or beats the loop even when the loop beats plain more-tokens, or measured effective multiplier at r=3-4 is below 1.5x. Then loops only trade tokens for depth and are not an effective parameter multiplier.
- Strong-thesis falsifier: any 10x to 10^4x effective-compute claim relying on iteration count, FERN flatness, or vendor benchmark equivalence without held-out loss at fixed FLOPs. Under phi=0.46, 10x effective depth needs about 150 passes and 10^4x about 5e8 passes.
- Inference-only falsifier: gains appear only on synthetic serial tasks or only above 5x average compute, or vanish on sealed text BPB. Then loops are a narrow reasoning gadget, not a BPB multiplier.
- AttnRes falsifier: if a2 at 4000 steps or on seed 8 does not keep a >= 0.02 BPB gain at comparable tokens, the loop arms' residual path is unconfirmed and no loop adoption follows.

## 7. Honest verdict

Strong thesis rejected for training and for average language-model loss. Fixed-parameter loops cannot buy 10x to 10^4x effective compute: the controlled exponent is r^0.46 against cost r, our local loop lines lost or went flat, and the best published compute-equivalent claims are 1.5x to 1.9x, with MoR's 1.89x parameter saving relying on adaptive routing plus more tokens. GLM's 2T-3T comparison is a vendor benchmark claim from continued training, not a controlled FLOP multiplier. FERN demonstrates flatness to 32768 passes and 38.1% compute saving from early exit, but its web NLL gain is only 0.022 nats from T1 to T4 and zero after. Weak thesis survives at inference: per-token allocation can give hard tokens 3x to 11x compute at 1.5x to 2x average cost, and CDQ is the cheap way to test whether 650M pass gains are concentrated enough to pay. Our AttnRes result is the brightest measured signal, -0.30 BPB at +22% step, but it is single-seed and unconverged; the loop arms are still pending. Do not ship a loop or fund a 10x effective-compute story before Phase 0 passes G-pay/G-flat, and then test CDQ with the sealed quota gate above.

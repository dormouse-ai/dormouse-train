# FUND-hypernetworks: generated and function-shaped weights at 650M / 16 GB

Wave F08, 2026-12-18. Read-only, no GPU, no git. Tags: **MEASURED** = local repo or CPU probe this session; **MEASURED(brief)** = task brief; **ESTIMATE** = arithmetic from measured constants; **PAPER** = published or secondary extraction; **DESIGN** = proposed, unmeasured.

## 1. Thesis

Hypernetworks do not multiply independent effective parameters per stored byte: a deterministic generator with `P_g` parameters and a `k`-dim code can emit millions of entries, but its image has at most `P_g + k` degrees of freedom (MDL bound). Evidence agrees: static weight generation compresses a few x and loses accuracy, Graph HyperNetworks predicts 24M parameters at far-below-trained quality, and HyperTransformer finds full-weight generation stops working as the target grows. The real multipliers are (a) structured/factored maps (Tensor Train, Monarch), ~2-7x whole-network storage/FLOPs in published work, and (b) context-conditioned fast weights, where capacity lives in state and time, not stored bytes. Our CPU probe of the prior 191M checkpoint shows dense FFN weights are not low-rank or Kronecker structured post hoc, so any win must be trained inside a structured family from scratch. Our stack is concentrated: 589.8M of 649.6M parameters (90.80%) are FFN. I propose a Kronecker Hyper-Gated FFN (KH-FFN): one shared bank of Kronecker-factored SwiGLU triples reused across all 30 sites; a tiny hypernetwork maps a layer code plus strictly causal chunk state to sparse top-K gates over that bank; dense weights are never stored. Best honest case: ~10x fewer stored params, ~113x materialized FFN entries per stored param, ~5.85 GB training memory saved, 3.69x fewer total matmul FLOPs at K=4, pending a quality gate. 10^4x is not defensible.

## 2. Arithmetic

### 2.1 Baseline at the measured point

| quantity | value | tag |
|---|---:|---|
| total params / non-FFN / FFN | 649,638,543 / 59,795,343 / 589,843,200 | MEASURED ledger |
| FFN share | 90.80% = 15 blocks x 2 parallel SwiGLUs x 19,660,800 + 15 routers x 1,280; 30 SwiGLUs = 90 matrices of 6,553,600 = 589,824,000 | MEASURED ledger |
| router state | experts=1, topk=1, shared=1 -> router grad identically 0 at 191M; second SwiGLU is a constant-weight parallel branch | MEASURED MOE-VS-DELTA / ledger config |
| forward FFN / forward total | 1.17965 / 1.37266 GFLOP/token | MEASURED ledger shapes |
| actual FFN / actual total | 4.87527 / 5.49032 GFLOP/token = 39.94 / 44.98 TFLOP/step at 8192 tok | MEASURED ledger |
| nominal 6N / step | 3.89783 GFLOP/token / 31.93 TFLOP/step | MEASURED ledger |
| step / throughput | 0.8957 s; 9,146 tok/s; 32.9M tokens/h | MEASURED(brief) |
| memory | 16.6 B/param peak; ceiling ~0.96B params at 8192 tok; current ~10.78 GB | MEASURED(brief) |
| grad+shadow+m/v (AdamW8Bit) | 6.50 GB/step for 649.6M = 10.0 B/param | MEASURED ledger |
| eval BPB | 3.869 at 32.7M tokens | MEASURED(brief) |

### 2.2 Static generated weights: no capacity multiplier; generation compute is not the blocker

A generator `g_phi(z_l)` with `P_g` params and per-layer codes `z_l in R^k` gives `W_l = g_phi(z_l)`. Information content of all generated weights is at most `P_g + L*k`; counting materialized entries as "effective parameters" is an error. A literal MLP generator emitting `P_gen=589.8M` FFN values with hidden width `h=16` needs `h*P_gen = 9.44B` params in its output layer (9.8x above the 0.96B ceiling), though generating it costs only `2*h*P_gen = 18.9 GFLOP` per forward (0.042% of 44.98 TFLOP/step; ESTIMATE). Tiling/sharing output (as in Ha et al.'s small kernels) shrinks params and caps family dimension. Compute is cheap; capacity and memory bind. Static full-weight verdict: at most 1x effective params per byte; published variants trade a few x params for accuracy loss.

### 2.3 Context-conditioned generation: per-token cost forces factored gates, not full weights

Materializing 589.8M FFN weights per token costs >=1.18 GFLOP/token just to emit numbers (91% of the 1.30 GFLOP/token nominal forward). A low-rank r=32 dynamic branch on all 90 FFN matrices emits `90*32*6400 = 18.43M` values/token: 36.9 MFLOP/token emission (2.8% of forward), but a generator with hidden width 64 has an output layer of `64*18.43M = 1.18B` parameters, above the 0.96B ceiling before any backbone (ESTIMATE). Ranks 8-16 still need 295M-590M generator params. Only small gate coefficients over a stored bank of structured factors are cheap: gate generation ~10-50 kFLOP/token; per-token cost is the K factor applications. Apparent per-token effective weight entries can be 10^2-10^4x stored params, but independent information is bounded by state + bank; that is reuse, not effective parameters.

### 2.4 Proposed KH-FFN arithmetic

Factor exact dimensions: `5120 = 80*64`, `1280 = 32*40`. Gate/up (5120x1280): one term `W = A kron B`, `A` 80x32, `B` 64x40 (5,120 params); apply `y = A X B^T` with `X in R^{32x40}` costs `80*32*40 + 80*40*64 = 307,200 MAC = 0.6144 MFLOP/token` vs dense 13.1072 MFLOP/token (21.3x cheaper per term). Down (1280x5120): `A` 32x64, `B` 40x80 (5,248 params); apply 266,240 MAC = 0.53248 MFLOP (24.6x cheaper). A bank triple (gate, up, down) = 15,488 params. 30 SwiGLUs x K active terms cost `K * 52.84 MFLOP/token` forward.

| K active terms | fwd FFN GFLOP/tok | actual total GFLOP/tok | FLOP reduction vs 5.49032 | fwd total reduction |
|---:|---:|---:|---:|---:|
| dense | 1.17965 | 5.49032 | 1.00x | 1.00x |
| 16 | 0.8454 | 4.1090 | 1.34x | 1.36x |
| 8 | 0.4227 | 2.3620 | 2.32x | 2.23x |
| 4 | 0.2114 | 1.4885 | 3.69x | 3.39x |
| 1 | 0.0528 | 0.8334 | 6.59x | 5.58x |

K>22 makes factored forward FLOPs worse than dense (ESTIMATE from shapes). Stored accounting with bank `B=256` triples = 3,964,928 params; hypernetwork = 15 causal projections 1280->64 (15 x 81,920 = 1,228,800) + shared per-site MLP (e_s 16 + z_c 64 -> 64 -> 256 logits: 10,752) + site embeddings 480 = 1.24M params; gate compute 3.10 MFLOP per 64-token chunk = 48.5 kFLOP/token (negligible). Total = 59.80M non-FFN + 5.21M FFN-side = **65.0M params: 10.0x fewer stored params**; FFN-side 589.8M -> 5.21M. **Materialized dense FFN entries per stored param = 589.8M / 5.21M = 113x** (148x counting bank alone), but independent degrees = 5.21M. Peak memory falls ~(589.8M - 5.21M) x 10.0 B/param = **5.85 GB** (10.78 -> ~4.93 GB if activation shapes/workspace stay equal; ESTIMATE; workspace unmeasured). Static export bytes: dense FFN ternary (1.58 bit/weight) ~117 MB; B=256 bank fp16 = 7.9 MB (15x less), 4-bit = 2.0 MB (59x less), assumes lossless factor quantization (ESTIMATE, unverified). Wall time: GEMM work shrinks ~3.7x at K=4, but non-GEMM (~0.35-0.40 s) + EMA (0.099 s) remain, so realistic step ~0.55-0.65 s, **1.4-1.6x faster**, not 3.69x (ESTIMATE). Multiplier answer: **10x stored params, 113x materialized FFN weights, 5.85 GB saved, 3.69-6.59x fewer FLOPs, ~1.5x wall**; 10x-10^4x independent effective params is false; 10^4x is ruled out by MDL and by the best whole-network evidence (TT 3.9-7.4x).

## 3. Primary literature (real; uncertainty marked)

- **HyperNetworks**, Ha, Dai, Le, arXiv:1609.09106 (ICLR 2017). Static CIFAR-10 WRN-40-2: ~0.15M params at ~93% accuracy vs ~2.2M dense at ~94% (PAPER; secondary table 7.23% vs 5.66% error, not primary-PDF rechecked). Dynamic HyperLSTM improves over LayerNorm LSTM with more params: PTB 1.267 -> 1.250 BPC (4.26M -> 4.92M), WMT 38.95 -> 40.03 BLEU (PAPER, secondary table). MNIST 12,544-weight kernel from a 4-number embedding and 4,240-param generator fits tiling/sharing, not arbitrary capacity. Static generation is lossy compression; dynamic moves weights into the sequence.
- **HyperTransformer**, Zhmoginov et al., arXiv:2201.04182 (ICML 2022). Generates all CNN weights from support samples; helps small target CNNs, but for larger targets only last-layer generation stays competitive (PAPER abstract + conclusion). Full-target weight generation does not scale with target size.
- **Parameter Prediction for Unseen Deep Architectures (GHN)**, Knyazev et al., arXiv:2110.13100 (NeurIPS 2021). Predicts all 24M ResNet-50 parameters in one forward pass, 60% CIFAR-10 accuracy; authors state accuracy is still far from trained networks (PAPER abstract).
- **Zhyper**, Abdalla et al., arXiv:2510.19733 (2025 preprint). Factorized hypernetwork generates context-aware LoRA adapters from text descriptions, up to 26x fewer parameters than baselines with competitive fine-tuning (PAPER abstracts; fine-tuning only, peer review not verified). Other 2024-2026 LLM hypernetwork hits (HyperEdit arXiv:2512.12544, HyperSteer arXiv:2506.03292, HyperLoader arXiv:2407.01411) generate adapters or steering vectors, not backbone weights; a 2026-12-18 search found no primary LLM-pretraining static hypernet result (absence not proof).
- **Tensorizing Neural Networks**, Novikov et al., arXiv:1509.06569 (NeurIPS 2015). TT-format VGG FC layer 25,088x4,096 (102.8M) -> 528 params (194,622x) with top-5 error 11.2 -> 11.5%; whole-network compression only 3.9-7.4x because other layers dominate; balanced shapes matter (PAPER abstract + results text). Both the 10^5x single-layer headline and the ~10x whole-network ceiling are real.
- **Monarch**, Dao et al., arXiv:2204.00595 (ICML 2022 oral). Structured block-diagonal/permutation matrices: GPT-2 small WikiText-103 ppl 20.6 -> 20.7 at 1.8x faster; BERT-large GLUE 80.4 -> 79.6 with 335M -> 144M params; ViT-B 86.6M -> 33.0M params, 78.5 -> 78.9% accuracy (PAPER; numbers read from arXiv HTML table extraction). Closest proven evidence for ~2-3x whole-model compression/FLOPs at near parity, not 100x.
- **MLP-Mixer**, Tolstikhin et al., arXiv:2105.01601 (NeurIPS 2021): token-mixing and channel-mixing MLPs with shared weights per axis reach CNN/attention-competitive ImageNet accuracy at similar cost (PAPER abstract/page; not a hypernet, no LLM weight-generation claim). Together with Monarch/TT this is the real tensor-product/factored evidence: 2-3x structured efficiency at parity, never 10^4x; a separate canonical "TensorProduct layer" primary source was not verified.
- **Fast weights**, Schlag, Irie, Schmidhuber, arXiv:2102.11174 (ICML 2021): linear attention is formally equivalent to fast-weight programmers; delta-rule writes beat additive outer products (PAPER abstract). Local KDA already belongs to this family.
- **Test-Time Training (TTT)**, Sun et al., arXiv:2407.04620 (ICML 2025): hidden state is an inner linear/MLP model updated by gradient steps; 125M-1.3B params, matched FLOPs, long context to 32k; TTT-MLP has memory-I/O problems (PAPER abstract). Local prototype: TTT-Linear ~= gated delta (<1 pt), rejected as KDA replacement; TTT-MLP not tested (MEASURED TTT-LINEAR, EXPERIMENTAL-TECH-SPECS section 8).
- **Titans**, Behrouz et al., arXiv:2501.00663 (NeurIPS 2025): neural long-term memory updated at test time, claims >2M context; memory module, not a static weight generator (PAPER abstract).
- **Implicit neural representations**: COIN (Dupont et al., arXiv:2103.03123) overfits an MLP per image, beats JPEG only at low bitrates; COIN++ (arXiv:2201.12904) stores modulations to a meta-learned base and needs second-order MAML; VC-INR (arXiv:2301.09479) outperforms several codecs on audio/video/images (PAPER abstracts). Evidence is per-sample data compression, not large trained-network weight compression; no 10^2-10^4x weight result found.
- **Local CPU probe (this session, MEASURED)**: on `train/runs/sft_posttrain_fix3/ckpt.pt` (191M dense2, d=768/d_ffn=3072; 650M v3 checkpoint not on disk), block 6 shared gate weight 3072x768: singular energy top-8/64/128 = 5.38/22.51/36.44% vs random 2.27/16.50/30.49%; Kronecker reshape (64x32)x(48x24), best K-term energy K=1/8/64/128 = 0.30/2.21/15.38/28.07% vs random 0.26/2.05/14.93/27.52%; cosine across layers and shared-vs-routed <= 0.0033. Dense FFN weights are not post-hoc low-rank or Kronecker compressible.
- Known closed locally: GaLore, ternary-master, MoE/Delta at 191M (-0.0011 BPB at 1.7x time), TTT-Linear as KDA replacement, per-pass LoRA; loops Phase 0 pending (brief). None re-opened here.

## 4. New mechanism: Kronecker Hyper-Gated FFN (KH-FFN)

DESIGN. Replace all 90 dense FFN matrices with:
1. **Shared Kronecker bank**: `B` triples `(A^g_b, B^g_b, A^u_b, B^u_b, A^d_b, B^d_b)` at shapes in 2.4; 15,488 params/triple. Default B=256 (3.96M); sweep B in {64,256,1024}.
2. **Hypernetwork gates**: per site s (30 SwiGLUs) and causal chunk c (64 tokens), `z_c = linear(mean of previous chunk's block inputs)` (strictly past tokens; zero for chunk 0), `logits = H_phi(e_s, z_c)` over B terms. Keep top-K (default 4), softmax within K, use the same gate vector for the site's gate/up/down triple.
3. **Implicit weight**: `W_s(c) = sum_j g_{s,j}(c) (A_j kron B_j)`; apply separably with two small matmuls per term; never materialize 5120x1280 or 1280x5120 tensors. Gradients flow to bank factors and selected gate logits.

What is new: generator output is a small sparse gate (avoids h*P_target blowup); the factor bank is shared across all layers and both parallel FFN branches (weight sharing by construction); Kronecker separability makes active terms 21-25x cheaper than dense at our shapes; context conditioning is causal chunk-level (a fast-weight FFN channel distinct from KDA and TTT-Linear).

Invariants (fail = red):
- I1 **No dense FFN weights**: state_dict has no [5120,1280] or [1280,5120] FFN tensor; exact count FFN params = B*15,488 + H_phi + embeddings; verifier recomputes and compares.
- I2 **Algebraic equivalence**: random gates/sites, reference `sum_j g_j (A_j kron B_j) x` in float64/numpy matches module pre-activation within relative tolerance 1e-4.
- I3 **Causality**: gates for chunk c unchanged when tokens in chunk c or later are perturbed (max abs logit diff 0).
- I4 **Counters**: `kron_terms` increments exactly 30 sites x 3 matrices x K per chunk per step; `kron_flops` matches `steps*30*K*(2*307200 + 2*307200 + 2*266240)`; any zero counter on enabled mechanism blocks the run (repo convention). Log `bank_terms_used`, gate entropy, cross-site gate cosine each eval.
- I5 **Non-collapse**: after warmup >=50% of B terms used in last 1000 steps; mean pairwise cosine of gate vectors across sites <0.95; zeroing z_c changes top-K sets or gate KL > threshold and hurts heldout BPB in ablation.
- I6 **Heldout BPB**: independent scorer reads exported logprobs plus fixed heldout bytes (same-bytes protocol); rejects 0.000/empty; paired seeds, all counts, 0 skipped.

External verifier: standalone read-only numpy script (proposed `verify/kh_ffn/check.py`) loads checkpoint + journal, runs I1-I6, materializes one layer in float64 for I2, recomputes FLOPs/counters, recomputes BPB from logprobs and byte file, emits machine-readable PASS/FAIL with every gate count. No model code, no learned judge.

## 5. Decisive cheap experiment on our card (<=50 GPU-h; CPU-only pre-check run)

**E0 (CPU-only, done in this doc, ~5 min):** post-hoc compressibility probe of existing FFN weights (singular and Kronecker spectra vs same-shape random). Negative at K<=128. No GPU spent. Kills the "compress current weights with hypernet factors" shortcut.

**E1 (decisive, ~22 GPU-h, hard cap 50; queue after Phase 0):** paired 650M-geometry A/B/C on the RTX 5070 Ti, 2 seeds each, same data order, 120M tokens/arm (14,648 steps at 8192 tok/step):
- A control: current dense ternary/nvfp4 FFN (2 parallel SwiGLUs), 0.895 s/step -> 3.65 h/seed.
- B KH-FFN static: B=256, K=4, gates from layer embedding only (z_c=0), same ternary pipeline on factors; estimated 0.60 s/step -> 2.44 h/seed (ESTIMATE; abort if >0.80 s/step).
- C KH-FFN dynamic: identical to B plus causal chunk gates from z_c (chunk 64).
Cost: 2 x (3.65 + 2.44 + 2.44) = 17.1 h training + eval/ckpt overhead ~30% = ~22 GPU-h. Eval at 32.7M and 120M tokens on the same heldout bytes as the 3.869 BPB point.

Pre-registered gate (all must pass):
- G1 quality: BPB(C) <= BPB(A) + 0.02 at 120M tokens (paired seeds, same heldout bytes).
- G2 hypernet value: BPB(C) <= BPB(B) - 0.02; zeroing z_c at eval degrades C by >=0.01 BPB; I5 non-collapse passes.
- G3 efficiency: peak memory <=75% of A at 8192 tok/step; step wall <=0.80x A (>=20% faster, graph on); I1-I4 pass with exact counters.
- G4 evidence: all counts logged, BPB independently verified; no protocol/test change.

Kill criterion (stop line, write negative result, no fishing): BPB(C) > BPB(A) + 0.05 at 120M tokens; or C not better than B by 0.01 BPB; or zero-z ablation <=0.005 BPB (gates decorative); or step wall >=0.90x A; or peak memory >=85% A; or I5 collapse (>80% bank unused or all sites same top-K); or I1-I4 red after one harness-bug retry only. If B/C step >0.80 s/step at 5M tokens, abort early (<2 GPU-h sunk) and record that factored low-bit kernels are the blocker.

## 6. Falsification

- **Information bound**: any claim that static hypernet weights give >1x independent effective params per stored byte is false by MDL; only materialized entries or per-token reuse exceed 1.
- **Quality collapse**: 10x smaller stored model loses on BPB at 120M or 32.7M tokens; structured sharing is too aggressive and the bank/gate family lacks capacity regardless of FLOPs.
- **Context gates decorative**: C ~= B or zero-z changes nothing; chunk-state capacity belongs in attention/KDA; close the hypernet branch.
- **Kernels erase the win**: FLOPs fall 3.69x but step time <1.2x faster because small Kronecker matmuls and non-GEMM/EMA dominate; structural win is memory-only, not expressivity/FLOP.
- **Sharing interference**: all 15 layers cannot share B=256 triples; quality returns only with near-dedicated terms (B>=720, >11M params): compression falls to ~50x FFN materialized, still ~8-9x total; aggressive 113x claim falsified, honest fallback multiplier is lower.
- **Post-hoc shortcut falsified**: E0 already shows Kronecker energy near random at K<=128 (2.21% vs 2.05% at K=8); no GPU time for checkpoint compression.
- **10^4x falsified** by MDL and published whole-network ceilings (TT 7.4x, Monarch 2-3x, HyperTransformer/GHN large-target negatives); report only measured G1/G3 ratios.
- **Benchmark artifact**: gain appears only at tiny token counts or synthetic text; require fixed real-text heldout bytes, multiple seeds, paired deltas.

## 7. Honest verdict

Hypernetworks are a weak bet as capacity multipliers: static generation is lossy compression with at most 1x independent effective params per byte; dynamic fast-weight variants help modestly by using context; the proven part of that channel (delta-rule fast weights) is already in KDA while local TTT-Linear was rejected. The only evidence-backed multiplier is structured/factored weights; applied to our 90.80%-FFN model it gives a real, quantifiable best case: 10.0x fewer stored params, 113x materialized FFN entries per stored param, 5.85 GB training memory saved, 3.69x fewer total matmul FLOPs at K=4 (6.59x at K=1), wall speedup likely 1.4-1.6x because non-GEMM and EMA remain. Quality is unproven and the strongest prior is negative (dense FFN weights are not Kronecker compressible post hoc), so this is worth exactly one ~22 GPU-h paired experiment after Phase 0, with the kill above. Claim ceiling if it passes: ~10x smaller stored parameter count (5.85 GB peak saved, ~54% of 10.78 GB) and ~1.5x wall at comparable BPB, not 10^4x effective params; if it fails, close hypernet/structured-FFN for this stack and spend on data, scale, and the compute levers in SPEED-FLOPS-LEDGER.

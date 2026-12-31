# FUND-scaling-law-crack (F13, 2026-12-18)

Read-only synthesis, one artifact. Tags: **[MEASURED]** local journal/config/file; **[ESTIMATE]** arithmetic from measured inputs; **[PAPER]** primary claim not replicated here; **[DESIGN]** proposal, not run.

## 1. Thesis

The scaling law is the enemy, and the arithmetic is unforgiving: with loss $L=A C^{-\alpha}$ and $\alpha\approx0.05$ (Kaplan's compute exponent $\alpha_C=0.050$; Muon's fitted $C^{-0.052}/C^{-0.054}$), one decade of compute buys only $10^{-0.05}=0.891$, an 10.9% relative loss drop [PAPER]. Reaching the loss of a $10^4\times$ larger compute budget at our compute requires a 37% loss constant cut ($k=10^{-0.05\cdot4}=0.631$), or an exponent doubled to $0.10$ (which squares the compute axis: at $10^4$ it matches the old law at $10^8$, an extra $10^4$ effective compute) [ESTIMATE]. Every primary intervention below is a constant move (Muon ~2x, data quality ~1.5-2x, vocabulary ~1.1x, 4-epoch repetition ~1.2-2x) or a narrow-domain benchmark move (Phi-1 ~220x less code-training compute on HumanEval, not loss) [PAPER]. No reviewed primary demonstrates an exponent change. Stacking constants realistically yields 5-30x effective compute, three to four orders below $10^4-10^5\times$. Also, our measured point is not on the asymptotic curve: 32.7M tokens at 650M is 0.05 tok/param, while local 191M total-BPB curve moves with apparent slope ~0.25 between 21M and 106M tokens (1.6811 -> 1.1247), and the current eval is agentic-SFT heldout (230,195 tokens, 2.911783 bytes/token), not pretraining domain [MEASURED]. The first job is a trustworthy baseline and more tokens, not a search for a miracle exponent.

## 2. Arithmetic, measured eval variance, feasibility

**Power-law currency (alpha=0.05, relative loss = relative BPB).** Effective compute multiplier for loss ratio $k=L_{\mathrm{new}}/L_{\mathrm{old}}$: $M_{\mathrm{eff}}=k^{-1/\alpha}=k^{-20}$. At BPB 3.869 (arm a, step 3999), 2% relative = 0.077 BPB, 5% = 0.193 BPB, 10% = 0.387 BPB, 20% = 0.797 BPB, 37% = 1.43 BPB [ESTIMATE].

| compute multiplier M | loss ratio $M^{-0.05}$ | relative loss drop | constant k needed for same M |
|---:|---:|---:|---:|
| 10x | 0.891 | 10.9% | 0.891 |
| 100x | 0.794 | 20.6% | 0.794 |
| $10^3$x | 0.708 | 29.2% | 0.708 |
| $10^4$x | 0.631 | 36.9% | 0.631 |
| $10^5$x | 0.562 | 43.8% | 0.562 |

Equivalently, a 5% constant reduction is 2.8x effective compute, 10% is 8.2x, 20% is 86.7x, 30% is 1,253x, 37% is 10^4x [ESTIMATE]. An exponent crack from 0.05 to 0.06 changes the 10^4x drop from 36.9% to 42.4%, worth 15x effective compute at that point [ESTIMATE]; no mechanism has shown such a slope change.

**Our compute point.** 649,638,543 params, 3.9 GFLOP/token nominal (5.49 executed with checkpoint recompute, 44.98 TFLOP/step at 8192 tok), 32.77M tokens seen = 1.28e17 FLOP nominal (1.80e17 executed) [MEASURED]. $10^4x$ = 1.3e21 to 1.8e21 FLOP; $10^5x$ = 1.3e22 to 1.8e22. SmolLM2-135M (2T tokens) is ~1.62e21 nominal FLOP, ~1.3e4x our run [ESTIMATE]. Local corpus 0.32B tokens = 39,035 steps = 9.7 GPU-h for 1 epoch at 650M (0.895 s/step); 4 epochs = 1.28B seen = 38.8 GPU-h and still only 2 tok/param vs ~13B for 20 tok/param [MEASURED/ESTIMATE]. Under the asymptotic law, matching a 3.869/0.678 loss ratio at alpha 0.05 would need ~1.3e15x compute; the discrepancy proves our point is in a transient and the eval domains differ, not that one lever closes it [ESTIMATE].

**Eval variance and SE.** No 131k-token eval exists in the Phase 0 journals: `eval_batches=16`, batch 1, seq 2048 = 32,768 scored tokens [MEASURED configs/loop_ab/a.toml]. A 131,072-token eval is 64 sequential 2048-token windows (131,136 raw tokens = 57% of the 230,195-token agentic-SFT heldout; manifest bytes/token 2.911783, config fallback 3.63578 unused by code) [MEASURED]. The one measured per-window distribution is `BENCHMARKS.md`: 32 windows spread over the stream, 65,504 tokens, BPB 1.3664 +/- 0.0508 SEM, per-window range 0.966-1.998, hence sigma_window = 0.0508*sqrt(32) = 0.287 BPB [MEASURED, 400M checkpoint, different protocol/domain]. Assuming iid windows: 16 windows (current) SE ~0.072 BPB; 64 windows (131k tokens) SE ~0.036 BPB, 95% CI +/-0.071 [ESTIMATE]. Resolving 0.02 BPB with two independent arms at 95% needs ~1,586 windows/arm (~3.2M tokens), and ~3,237/arm (~6.6M tokens) for 80% power; at 64 windows a 0.02 BPB delta is inside noise unless the same windows are paired across arms and the result is replicated [ESTIMATE]. Replication is mandatory because process noise is larger: process reruns at 191M/2000 steps scattered 1.3-3.0 BPB across arms (identical-config nondeterministic 2.96; resumed arm 1.33), while the deterministic-algorithm rerun differed 0.0 (`runs/selfmod/noise_floor.json`), and single-seed arm a eval BPB swings 4.05@1249 -> 4.20@1999 -> 3.87@3999 [MEASURED]. Current arm a LR 5e-6 is a smoke fit-probe value, not tuned [MEASURED config comment]; no gate should run before a 4-point LR ladder and a 2-seed baseline.

**Feasibility of candidate axes (max realistic constant, not exponent).** All mechanisms below are constants; none is evidence of an exponent change.

| axis | evidence | local status | expected $M_eff$ |
|---|---|---|---:|
| Muon optimizer | 52% FLOPs to match AdamW, 399M-1.5B models; 48-52% at 17.5M-203M [PAPER] | code present; route refuses 3D KDA conv, LR 12-48x too small, not graph-capturable [MEASURED] | 1.5-2x |
| Data quality filter | DCLM 7B/2.6T 64% MMLU, 40% less compute vs MAP-Neo; FineWeb-Edu MMLU 33->37, ARC 46->57 fixed tokens [PAPER] | hard15 already upstream-filtered; local filter A/B broad +0.023, fail; dedup pool x1.008, null [MEASURED] | 1.2-1.5x, raw pool only |
| Repetition (<=4 epochs) | <=4 epochs negligible vs unique, >4 decays to zero; 0.1% repeated 100x causes double descent [PAPER] | local policy "never second epoch"; 0.32B corpus fits 4 epochs [MEASURED] | 1.2-2x + 4x tokens |
| Vocab 64k | optimal vocab grows with compute; 3B 32K->43K ARC-C 29.1->32.0 at 2.3e21 FLOPs [PAPER] | local -11.25% tokens on heldout (pure vocab -4.91%) [MEASURED]; BPB unclaimed | 1.05-1.13x |
| AttnRes (P1) | local 3.8544@1749 vs plain 4.1583@1749, -0.304 BPB, +0.8% FLOP, +23% wall [MEASURED/stale brief; live a2 journal read stops at step 999 = 3.9908] | needs 4000-step completion + seed 8; plain 1749 is a transient | unknown, 1.0-1.5x |
| MoE active fraction | fine-grained MoE beats dense and gap widens with scale; fit range >=2.95e18 FLOPs [PAPER; range from local note] | 1+1 MoE lost 0.4975 BPB at 191M; real E8k2/E16k4 pilot not run; 16 GB caps total ~0.9-1.2B | 2-3x if it works, unproven below 1e18 |
| Precision (ternary/nvfp4) | ternary parity only >=3B/100B; tax 0.23-0.33 nats at <600M [PAPER/local ESTIMATE] | FLOP-neutral for loss; speed/export only | 1.0x loss |
| Loss: multi-token | 13B: 12% more HumanEval, 17% MBPP; 4-token up to 3x faster inference [PAPER] | local MTP BPB 1.758 vs 1.362 control, acceptance 10.84% vs 40% bar, CLOSED [MEASURED] | ~1.0x, do not revive |
| RL/RLVR | RLVR bounded by base pass@k; distillation expands patterns [PAPER] | local gate requires pass@1>=20% and pass@8-pass@1>=10 pts; not met | post-train only, no pretrain constant |
| Synthetic/verified | Phi-1 1.3B/7B unique -> 50.6% HumanEval (~220x less code-training compute than StarCoder); TinyStories <10M coherent; collapse if replacement, safe if accumulation [PAPER] | no pretrain synthetic mix tested | unknown; candidate below |

Closed locally and not re-proposed without a new mechanism+verifier: loops (G-pay fails: +0.0358/+0.0283, production +0.188/+0.372), GaLore +0.237, ternary master 98.71% fail, LSA/mass 0.838 close, CSA/HCA relerr 0.69-0.92, JEPA +17.9%, MTP fail, MoE 1+1 fail [MEASURED local reports].

## 3. Primary literature (real IDs, verified or marked)

- Kaplan et al. 2020, arXiv:2001.08361: loss power laws over 7 orders of magnitude; $\alpha_C=0.050$ for compute (exponent from paper body, abstract verified). Basis for alpha ~0.05.
- Hoffmann et al. 2022, arXiv:2203.15556: $L=E+A N^{-\alpha}+B D^{-\beta}$, $\alpha=0.34$, $\beta=0.28$, $E=1.69$ nats, ~20 tok/param (verified in local PDF read).
- Besiroglu et al. 2024, arXiv:2404.10102: Chinchilla third-procedure replication fails to fit reconstructed data and reports implausibly narrow intervals; treat Chinchilla constants as uncertain (abstract verified).
- Muennighoff et al. 2023 (v5 2025), arXiv:2305.16264: up to 4 epochs repeated data gives negligible loss change vs unique; more repetition decays toward zero value; 400 runs up to 900B tokens and 9B models (abstract verified).
- Hernandez et al. 2022, arXiv:2205.10487: repeating 0.1% of data 100x degrades an 800M model to 400M-level performance; double descent mid-training (abstract verified).
- Li et al. 2024, arXiv:2406.11794 (DCLM): 7B/2.6T tokens, 64% 5-shot MMLU; +6.6 pp over MAP-Neo with 40% less compute; comparable to Llama-3-8B MMLU at 6.6x less compute (abstract verified).
- Penedo et al. 2024, arXiv:2406.17557 (FineWeb): 15T token corpus, FineWeb-Edu 1.3T; local research summary of paper: 1.71B/350B tokens MMLU 33->37, ARC 46->57 fixed tokens, but higher perplexity on broad web (distribution narrowing; local PAPER summary, not re-read here).
- Gunasekar et al. 2023, arXiv:2306.11644 (Phi-1): 1.3B, 7B unique tokens (~8 epochs, >50B seen), 4 days on 8xA100, 50.6% HumanEval / 55.5% MBPP; synthetic textbook <1B + 180M exercises; code-specialized, "breaking scaling laws" is a benchmark claim, not a general loss exponent (abstract verified).
- Eldan & Li 2023, arXiv:2305.07759 (TinyStories): GPT-3.5/4-generated simple stories let <10M-parameter models produce coherent English (abstract verified).
- Shumailov et al. 2023, arXiv:2305.17493: replacing real data with generated data causes model collapse; Gerstgrasser et al. 2024, arXiv:2404.01413: accumulating real+synthetic data avoids collapse (abstracts verified).
- Tao et al. 2024, arXiv:2407.13623: vocabulary scaling, 33M-3B params, up to 500B chars; optimal vocab grows with compute; Llama2-70B optimal >=216K; 3B 32K->43K ARC-C 29.1->32.0 at 2.3e21 FLOPs (abstract verified).
- Moonshot AI 2025, arXiv:2502.16982 (Muon is Scalable): 399M-1.5B dense scaling fits, 8.9-39B tokens; ~52% training FLOPs to match AdamW; fitted $2.506 C^{-0.052}$ (Muon) vs $2.608 C^{-0.054}$ (AdamW); Moonlight 3B/16B MoE 5.7T tokens (abstract/table verified via search). Mehta et al. 2025, arXiv:2509.24406: 17.5M-203M, 48-52% FLOPs, 2-4% lower final loss (abstract verified).
- modded-nanogpt speedrun: 45 min llm.c GPT-2 small baseline -> 0.665 min record #92 (2026-08-30) on 8xH100 at FineWeb val <=3.28; tokens 10B -> <330M per repo; stack includes Muon, architecture, FP8, data ordering, sampled softmax and hashed n-gram table; run-to-run scatter ~5 millinats. Fixed 124M/3.28 target, proof that recipe constants stack, not an exponent change (repo/search verified).
- Gloeckle et al. 2024, arXiv:2404.19737 (MTP): 13B models +12% HumanEval/+17% MBPP vs next-token; 4-token prediction up to 3x faster inference; no general loss-exponent claim (abstract verified). Local MTP closed.
- Krajewski et al. 2024, arXiv:2402.07871: fine-grained MoE beats dense, gap widens with scale; local note says fit range >=2.95e18 FLOPs, above our 1e16-1e17 (abstract verified; range local note).
- Yue et al. 2025, arXiv:2504.13837: RLVR improves small-k but base model wins at large pass@k; distillation expands capability (abstract verified).
- Ma et al. 2024, arXiv:2402.17764 (BitNet b1.58) and Liu et al. 2025, arXiv:2502.02631 (ParetoQ): ternary parity claimed only >=3B/100B; local ternary tax 0.23-0.33 nats <600M (verified in local RESEARCH50-chinchilla-ternary from PDFs).

## 4. NEW mechanism/candidate: VSA (Verifier-gated Synthetic Accumulation)

**Top-3 for the constant-finder program:** (1) Muon repair + LR calibration, the strongest verified constant (~2x, cheapest, code mostly present); (2) data recipe at the data wall: build a real pretrain heldout, use <=4 epochs over the 0.32B corpus, and test top-decile filtering only on a raw pool (DCLM/FineWeb-Edu evidence; local filter on filtered hard15 failed); (3) VSA, the only route that can create tokens beyond the 0.32B local wall without frontier compute, with Phi-1/TinyStories/accumulation evidence and an explicit anti-collapse design.

**VSA spec [DESIGN].** Generate synthetic pretraining documents for a verifiable domain (math, code, agentic tasks) with programmatic oracles, keep only documents carrying an external certificate, and accumulate them with the real corpus at a fixed pre-registered share (e.g. 10-25%), never replacing real data. Do not use our own unverified generations for replacement: Shumailov collapse applies to replacement, Gerstgrasser accumulation avoids it.

**Invariants (must all fire and be journalled):** I1 every synthetic doc has a verifier record (generator id, task family, certificate, pass=1; fail count >0 tracked); I2 synthetic share is fixed and real tokens stay >=75%, real epochs <=4; I3 zero heldout overlap by exact doc hash and MinHash cluster; I4 manifest arithmetic exact (tokens=file_size/2, tokenizer sha, bytes_per_token per stream, synthetic_tokens+real_tokens=seen tokens); I5 near-dup rate and unique-synthetic count logged; I6 broad/pretrain-domain heldout BPB must not regress while target improves.

**External verifier [DESIGN].** Separate script independent of the generator: re-runs each certificate in a sandbox (e.g. `python -I` with timeout for code, second symbolic/integer implementation for math), recomputes MinHash overlap against both heldouts, checks manifest hashes/arithmetic and that counters are nonzero, with negative controls (inject one invalid doc, one heldout copy; both must fail). Exit nonzero on any violation; zero verifier or counter rows void the run.

**Why VSA and not the closed lines:** it is not MTP/loop/MoE/GaLore; it targets data supply, not loss shape. Honest ceiling: narrow-domain Phi-style gains are possible, general pretrain exponent change is not claimed.

## 5. Constant-finder program and decisive cheap experiment

**Phase 0, CPU only (0 GPU-h):** freeze a disjoint pretrain heldout from the 0.32B corpus (current `data-pretrain-bound/heldout.bin` is 0 bytes [MEASURED]); define eval-v1 as 64 sequential 2048-token windows = 131,072 tokens plus the 230k agentic heldout as guardrail; save per-window losses so SE is bootstrapped, not extrapolated; record tokenizer sha, bytes/token, manifest. Build VSA corpus (~30M verified tokens enough for 25% of 98M tokens) and verifier; run negative controls that prove the verifier fails bad docs/leaks.

**Phase 1, GPU <=50 GPU-h (all paired, same init/data order, fixed eval windows):**
- LR ladder at 650M: 4 LRs x 400 steps (~0.4 GPU-h); then 2-seed baseline 4000 steps (2 x 0.994 h); adds seed/recipe noise floor.
- Muon repair arm: fix `route()` for 3D conv/a_bias/beta, graph-safe batched Newton-Schulz, LR sweep; 650M 4000 steps x 2 seeds (+ LR ladder) ~3-4 GPU-h.
- VSA screen at 191M, 3 seeds x 2 arms, 12,000 steps = 98.3M tokens each (1.08 h/run at 25,344 tok/s; 6.5 GPU-h): control real-only vs +25% VSA, primary pretrain heldout 131k BPB, secondary agentic heldout. Confirm at 650M: 2 seeds x 2 arms x 4000 steps (~4 GPU-h), repeat on 8k-token slice if positive.
- (Optional after gates) 64k vocab re-encode and paired run ~0.5 GPU-h; AttnRes completion + seed 8 ~2-3 GPU-h.

**Pre-registered gate (VSA):** adopt only if paired mean Delta BPB on pretrain heldout <= -0.02 at 191M screen in >=2/3 seeds and <= -0.02 at 650M in both seeds (95% paired bootstrap CI excludes 0), agentic guardrail Delta <= +0.01, and broad/pretrain guardrail not negative beyond +0.01; report tokens-to-equal-BPB if curves cross. Equivalent currency: relative loss drop >=2% = >=2.8x effective compute; a >=10% relative drop (=8x) would be a real constant find. **Kill:** Delta BPB > -0.005 at 191M screen, or any leak/verifier failure/zero counter, or broad-domain regression > +0.01 with target gain (classify as narrowing, not a crack). One extension maximum, pre-registered, no seed shopping. Muon gate: >=1.5x tokens-to-equal-BPB or Delta BPB <= -0.02 at iso-FLOPs on 2 seeds; kill if no win at 4000 steps.

## 6. Falsification

- Exponent thesis is falsified if any mechanism shows a fitted slope change across >=3 compute budgets with 95% CI excluding alpha 0.05, without an eval/tokenizer/domain change; none of the reviewed papers reports this, and our single 32.7M-token point cannot identify a slope (do not fit five parameters to one point).
- VSA is falsified by: no pretrain-heldout gain at two seeds (Delta > -0.005 at 191M), or gain only on agentic heldout while pretrain/broad regresses (narrowing), or any heldout overlap, or verifier bypass.
- Muon is falsified at our stack if repaired route + calibrated LR gives <1.5x tokens-to-equal-BPB at 650M/4000 steps, or if the graph/optimizer speed cost eats the gain (measured wall, not FLOP claims).
- Constant stacking is falsified if cumulative measured $M_eff$ across Muon, data recipe, vocab 64k, AttnRes reaches >=100x at 2 seeds; that would still be 100x short of 10^4x, so the 10^4-10^5x frontier gap claim would need a new kind of mechanism.
- Measurement falsifier: if a 131k-token direct bootstrap shows SE > 0.07 BPB at our checkpoint, all 0.02 BPB gates must be re-scaled or widened before any run.

## 7. Honest verdict

No credible path to a $10^4-10^5\times$ crack on one RTX 5070 Ti from the reviewed mechanisms. Exponent changes are empirically unsupported; constants stack to an estimated 5-30x (optimistic upper end maybe 50x) at non-trivial engineering cost, i.e. roughly 8-15% relative loss reduction, not 37-44%. The dominant available gain is boring: our 650M model has seen 0.05 tok/param, the corpus is 0.32B tokens (0.49 tok/param, 13B needed for 20 tpp), the eval is on the wrong domain, LR is untuned, and the run is single-seed; fixing those and running 4 epochs plus speed work (Muon, fp4 backward, fused kernels) is worth more than any architecture novelty and fits in days on this card. VSA is the only candidate that could break the local data ceiling and is worth a pre-registered <=15 GPU-h test (CPU build first), but expect domain-specific gains, not a general scaling-law crack. Do not close or revive closed lines without the gate above; report failures with journals and seeds.

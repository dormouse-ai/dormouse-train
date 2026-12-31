# FUND-test-time-training: per-instance fast weights under a one-card-day budget

Wave F01, 2026-12-18. Read-only in `/home/sehaxe/dormouse2`; no GPU, no code edits, no git. Tags: **MEASURED** = repo/journal/brief fact; **PAPER** = primary literature, not replicated here; **ESTIMATE** = arithmetic from stated inputs; **DESIGN** = proposal/gate, not run. Related closed/local lines: TTT-Linear as KDA replacement (`TTT-LINEAR.md`, G1 FAIL), memory-as-weights (`RESEARCH50-memory-weights.md`), inference-time search (`FUND-inference-search-persistent.md`); none is reopened.

## 1. Thesis

Test-time training (TTT) / per-instance fast weights move learning from shared pretraining into per-problem adaptation. On one RTX 5070 Ti, 24 h at our measured training rate buys 24x the FLOPs of the entire 4000-step run (4.34e18 FLOP) or 96.5k optimizer steps, so a single problem could receive more adaptation compute than the model's whole pretraining. That makes TTT the only lever whose multiplier scales with wall-clock rather than corpus size. But the literature shows the multiplier applies to *instance-specific inference* (context internalization, few-shot rules, distribution shift), not to missing parametric world knowledge: gains are 3-7 points or up to 6x on ARC with an 8B TTT-aware base plus LoRA, while 24 h adds only ~1.4 decades against a 10^4-10^5x gap and cannot be spent 24 h per problem across a benchmark. Verdict up front: **likely dead as a general gap-closer; speculative only as a narrow, verifier-certified per-problem adapter.** The new mechanism below is built to be killed cheaply on our card.

## 2. Arithmetic: what TTT multiplies

Measured constants: 649.6M params, 15L d1280, KDA:GQA 2:1, ternary+nvfp4, d_ffn 5120; 0.895 s/step @ 8192 tok = 9146 tok/s; nominal 6N = 3.9 GFLOP/token, actual matmul 5.49032 GFLOP/token, 44.977 TFLOP/step; 32.7M tokens seen = 4000 steps ≈ 0.994 GPU-h; eval BPB 3.869; AttnRes P1 −0.30 BPB@1749 vs plain; memory ceiling ~0.96B params at 8192 tok/step; card peaks fp4 483 TF, bf16 90.5 TF, 729 GB/s [MEASURED: brief; SPEED-FLOPS-LEDGER-2026-12-18 §1-2].

| Quantity | Value | Tag |
|---|---:|---|
| 24 h at 0.895 s/step | 86,400 / 0.895 = 96,536 steps; x8192 = 790.8M token-passes | ESTIMATE |
| 24 h actual matmul FLOPs | 96,536 x 44.977 TFLOP = 4.34e18 FLOP; / 1.80e17 FLOP (4000-step run) = **24.1x whole pretraining run** | ESTIMATE |
| 24 h forward-only token stream | 1.373 GFLOP/tok fwd; 0.86-1.73B generated tokens/day at 10-20k tok/s (F03 anchor) | ESTIMATE |
| 10x pretraining continuation | 32.7M -> 327M seen = +36,000 steps x 0.895 s = **8.95 GPU-h** (one full local 0.32B epoch = ~9.7 GPU-h) | ESTIMATE |
| Frontier pretraining gap | 4.34e18 vs 1e25-1e26 = 2.3e6-2.3e7x short; taking brief's 10^4-10^5x as given, 24x multiplier leaves 4e2-4e3x uncovered | ESTIMATE |
| Epochs on one 8192-token prompt | 790.8M / 8192 = 96.5k epochs over the *same* prompt; without new synthetic data, information is capped by prompt bits | ESTIMATE |
| BPB target for 10x tokens at 3.869 | Chinchilla-form β=0.28, E=0.7 placeholder: 10x tokens ≈ −1.51 BPB (E=0 bound −1.84) | ESTIMATE, from FUND-learned-objectives |
| Akyürek 8B ARC TTT cost | 12 A100-h per 100 tasks = 0.12 A100-h/task (8B, LoRA r128) | PAPER |
| Our-card equivalent | scale by bf16 peak/MFU and 650M/8B params: ~0.02-0.06 card-h/task = 70-220 s; 24 h ≈ 400-1200 tasks, not one problem | ESTIMATE |
| Memory for per-instance AdamW | frozen 650M fits; full-model states ~6.5 GB (grad 1.3 + shadow 2.6 + m/v 2.6) plus activations; rank-16 LoRA ~10M params (~1.5%) fits | MEASURED ledger / ESTIMATE |

Consequences: (i) TTT multiplies **per-problem effective compute**, max 24x current training run per problem on one card; (ii) it does not multiply **shared knowledge per parameter** or corpus tokens; (iii) on a corpus-scale BPB eval, 24 h/problem x N problems costs 24N GPU-h (128 docs = 3072 GPU-h), so per-problem 24 h is a persistent-mode budget for a few hard problems, not a pretraining substitute; (iv) to be a 10x-compute substitute on our BPB point it must deliver ~−1.5 BPB, at least 5x more than any published TTT/dynamic-eval effect on general text [PAPER/ESTIMATE].

## 3. Primary literature (what was tried, what it gave)

| Line | Primary works (arXiv) | Result / relevance | Uncertainty |
|---|---|---|---|
| Fast weights / linear-attention lineage | Ba et al. 2016, arXiv:1610.06258; Schlag et al. 2021, arXiv:2102.11174 | Outer-product fast weights and delta-rule update; linear transformers are fast-weight programmers. Our KDA is already this family; adding in-layer fast weights is not new. | Pre-LLM-scale evidence; qualitative |
| TTT layers | Sun et al. 2024, arXiv:2407.04620; Sun et al. 2020, arXiv:1909.13231; Liu et al. 2026, arXiv:2602.21204; Zhong et al. 2026 (E²-TTT), arXiv:2608.21308; Zhang et al. 2025 (LaCT), arXiv:2505.23884 | TTT-Linear/MLP match or beat Mamba/Transformer at long context; E²-TTT trains to 1.3B from scratch, >90% passkey at 8x context; LaCT uses 2K-1M chunks, fast weights up to 40% of params, notes prior small-chunk TTT <5% FLOP util; KV-binding TTT is expressible as linear attention (not memorization). Local prototype: TTT ≈ gated delta, both < linear accumulation in consistent-recall task (G1 fail). | Paper ppl figure-only/TPU; not drop-in; local test single-seed synthetic |
| Neural test-time memory | Behrouz et al. 2024 (Titans), arXiv:2501.00663; Behrouz et al. 2025 (ATLAS), arXiv:2505.23735; Zhao & Jones 2026 (FwPKM), arXiv:2601.00671 | Titans claims >2M-context NIAH; ATLAS optimizes memory at test time; FwPKM updates sparse product-key slots by chunk-level TTT, NIAH 128K after 4K training. All require training the memory module; not per-problem drop-in. | ATLAS abstract-only here; claims unreplicated locally |
| In-place MLP fast weights | Feng et al. 2026 (In-Place TTT), arXiv:2604.06169; Ouyang et al. 2026 (TTT-NTP), arXiv:2606.21803 | In-Place TTT repurposes MLP W_down, ICLR 2026 Oral; 4B up to 128k. Secondary summary: Qwen3-4B RULER@128k 77.0 vs 74.8. TTT-NTP aligns write to next-position hidden state, ridge closed form on ≤8192-token suffix, 5-7 adapted layers, extra d² projection; +3.9/+3.0/+4.1/+2.9 avg RULER Full-13 on Llama-8B/Mistral-7B/Qwen3-4B/Qwen3-0.6B; +5.6/+3.7 LongBench-v2; preserves aggregate general capability. TTT-NTP matched-budget table: In-Place TTT 51.76 vs Base 55.80 on Llama-8B after 0.4B CPT (−4.04). Requires 0.1-2B-token TTT-aware CPT; inference-only qTTT baseline mixed (+0.24, −4.71, +0.61, +0.38). | In-Place 77.0 vs 74.8 is secondary summary, not primary text read; In-Place and TTT-NTP conflict across setups; no throughput numbers fetched |
| Selective / limited utilization | Wu et al. 2026 (Select-TTT), arXiv:2610.36794; Kim et al. 2026, arXiv:2612.20740 | Select-TTT: In-Place TTT benefit largely disappears on realistic web long-context QA; query-conditioned write strength gives +3.8/+3.4 over IP-TTT on LongMemEval-S (Llama/Qwen), +4.0/+1.6 over baseline. Kim et al. (Dec 13 2026): across six rules, TTT-Effect (enabling inference update) ≈0.0/+0.1/0.0 at 16k/32k/64k and −0.1 to −2.5 at 128k despite TTT-aware training; TTT-Benefit can be positive with near-zero fast-weight effect; amplifying writes damages pretrained capabilities. | Select numbers from PDF snippet, not full read; Kim is 5-day-old preprint |
| Few-shot per-task TTT | Akyürek et al. 2025 (ICML), arXiv:2411.07279 | 8B Llama fine-tuned on synthetic ARC tasks: ARC pass@2 18.25% -> 47.1% with per-task LoRA r128 (up to 6x on 80-task dev: 5% -> 29%); 53.0% with BARC base; 61.9% with program-synthesis ensemble; BBH 10-shot 50.5% -> 57.8% (+7.3 pp) with r64 LoRA; leave-one-out + augmentations required; 12 A100-h per 100 ARC tasks, BBH full TTT+inference ~15 min A100 (reported scope ambiguous); 2/27 BBH tasks decline ≥2 pp. | Requires initial fine-tuning on synthetic data; 8B not 650M; semi-private 47.5%; dev subset 80 tasks |
| Streaming per-doc TTT | Krause et al. 2017/2018, arXiv:1709.07432; Krause et al. 2019, arXiv:1904.08378 | Dynamic evaluation (gradient steps on recent history): PTB 51.1, WikiText-2 44.3 ppl; Transformer-XL enwik8 0.99 -> 0.94 bpc, text8 1.08 -> 1.04 bpc, WikiText-103 18.3 -> 16.4 ppl (~5-10% relative gain). | Classic unconstrained update; no acceptance gate; dataset-specific |
| Reasoning TTT limits / verifier-gated prior art | TEMPO arXiv:2604.19295; VDS-TTT arXiv:2505.19475; ASCENT arXiv:2610.05303; LiST (EMNLP 2026 Findings) | TEMPO: existing reasoning TTT plateaus and does not benefit from more test-time compute; labeled critic recalibration needed; AIME OLMO3-7B 33.0->51.1, Qwen3-14B 42.3->65.8. VDS-TTT uses verifier-selected pseudo-labels + LoRA; ASCENT self-distills verified agent trajectories into persistent LoRA; LiST/TRUST-ADAPT use safe-fallback/rollback gates. Verifier-gated TTT is already occupied; mechanism must add a distinct certificate. | TEMPO abstract-only; VDS-TTT/ASCENT/LiST metrics not verified here; preprint/peer status mixed |

## 4. New mechanism: Verifier-Certified Dual-View Episodic Fast Weights (VC-TTT)

Frozen base θ (bit-exact, never edited). For problem p, adaptation data X_p is split into disjoint train views A, B and a held-out deterministic verifier V (all strictly before the evaluated tokens; for few-shot, disjoint demonstration folds; augmentations assigned whole views). Train two zero-initialized rank-r LoRA deltas Δ_A, Δ_B independently on A and B. Verify with score S(V; θ+Δ) (NLL/BPB or exact-match). Commit Δ = ½(Δ_A+Δ_B) for evaluation only if **both** deltas improve S over base by ≥δ, their predictions on V agree within τ, and a fixed anchor slice shows regression ≤ε; else g_p=0 and output is the frozen base. State is discarded after the problem.

Formal invariants (machine-checkable):
- **I1 Separation/causality:** train, verify, and eval token sets are pairwise disjoint; no adaptation or verification token is at or after the first evaluated token; for streaming, all are a strict prefix.
- **I2 Base anchor/reset:** θ is immutable; zero delta reproduces base logits bit-for-bit; no cross-problem state; rejecting delta gives exact base output.
- **I3 Certified commit:** g_p ∈ {0,1} is computed only by the external deterministic verifier on V, never by a learned model; acceptance requires margin ≥δ over base; counters accept/reject/fallback must move or the run is invalid.
- **I4 Dual-view consensus:** A and B share no token/augmentation; if held-out improvement signs disagree, or their verifier predictions differ beyond τ, reject. (Ablate single-view.)
- **I5 Budget:** adaptation FLOPs and token-passes capped at B_p; LoRA rank/state bounded; reported wall-clock must match the step counter.

External verifier: fixed scoring function outside the trained parameters — held-out NLL on an earlier disjoint segment for text/BPB; exact-match checker on held-out demonstration labels for few-shot; unit test/symbolic checker for code/math. Ground-truth labels of evaluated targets are never read.

Novelty boundary (honest): per-task LoRA TTT [Akyürek], verifier-filtered TTT [VDS-TTT], verified-experience self-distillation [ASCENT], fallback gates [LiST/TRUST-ADAPT], and in-place MLP fast weights [In-Place TTT/TTT-NTP] all exist. Relative to them, VC-TTT adds *dual-view disjoint consensus + deterministic held-out certificate + exact base anchor* on a frozen low-bit small model; no priority claim. The test target is general held-out continuation BPB, where Akyürek-style demo labels do not exist.

## 5. Decisive cheap experiment on our card (≤50 GPU-h; pre-registered)

**Stage 0 (CPU-only, <1 GPU-h):** invariant checker on tiny random input / logged run: zero-delta bitwise equal logits; g=0 bitwise base; train/verify/eval masks disjoint; counters `ttt_accept/ttt_reject/ttt_eval_tokens` > 0; shuffled-prefix control injected.

**Stage 1 (GPU, ~32 GPU-h):** use the existing 650M checkpoint and the held-out slice/harness that produced BPB 3.869 (or freeze 128 held-out 8192-token docs before any adaptation; 1,024 eval tokens/doc). Freeze base; rank-16 LoRA on attention projections + FFN down projections (~10M params [DESIGN]); train 6144-token prefix, verify 1024, evaluate last 1024 causally. Full-model NTP adaptation cost anchored at measured 0.895 s per 8192 tokens [MEASURED]; 10 GPU-h across 128 docs = 2.57M token-passes/doc ≈ 419 epochs on 6144 tokens [ESTIMATE].

| Arm | Adaptation | Total budget | Purpose |
|---|---|---:|---|
| A0 base | none | ~0.03 GPU-h eval | frozen baseline BPB |
| A1 ungated TTT | single-view LoRA, no verify gate | 10 GPU-h total | does adaptation alone help? |
| A2 VC-TTT | dual-view + verifier + fallback; sweep | 0.1 / 1 / 10 GPU-h total | scaling + certification |
| A3 pretrain control | continue base 32.7M -> 327M tokens (10x) | 8.95 GPU-h | equal-compute shared-compute baseline |
| Controls | shuffled-prefix LoRA; base-anchor slice; zero-delta | included | leakage/regression |

Total ≈ 0.1+1+10 (A2) + 10 (A1) + 8.95 (A3) ≈ 30 GPU-h + eval overhead; Stage 2 (≤17 GPU-h) runs only if Stage 1 passes and pushes 8 held-out docs to ~2 GPU-h/doc (~26x the Stage-1 top per-doc budget) to test slope beyond 1 h.

Pre-registered gates:
- **G1 equal-compute:** at 10 GPU-h total, A2 must beat A0 by ≥0.30 BPB (matching AttnRes P1's measured −0.30) **and** beat A3's ΔBPB (paired-doc bootstrap 95% CI lower > 0). If A3 ≥ A2_10h, TTT is a worse use of our FLOPs.
- **G2 mechanism:** A2_10h beats A1_10h by ≥0.02 BPB (95% CI > 0); verifier acceptance ≥20% of docs; accepted docs mean ΔBPB > 0; verifier score gain correlates with eval gain (Spearman > 0.2); rejected docs are bitwise base.
- **G3 scaling:** A2 ΔBPB increases from 0.1 to 1 to 10 GPU-h; Δ(1h -> 10h) > 0 with 95% CI lower > 0. Plateau before 1 h already falsifies 24 h usefulness.
- **Controls:** shuffled-prefix |ΔBPB| < 0.02; base-anchor regression ≤ 0.02 BPB; zero-delta bit-exact; counters valid.

**Kill criterion:** any of G1 fail (especially A3 ≥ A2_10h or A2_10h < 0.30 BPB), G3 fail (no positive 1h->10h slope), or G2 verifier acceptance < 10%/uncorrelated with eval. On kill: stop, no 24 h runs, no architecture work. On pass (unlikely): only a narrow certified-adapter line, not a frontier-parity claim.

CPU-only fallback if GPUs stay owned: run Stage 0 invariants plus a tiny-model (≤20M) replica of the same split/gate on CPU; it can falsify the gate mechanics but is not decisive for 650M quality.

## 6. What would falsify it

- Equal-FLOP test: per-document TTT gain ≤ 10x-pretraining gain at matched total compute (G1) falsifies "spend test-time instead of pretraining".
- Plateau: BPB gain stops before 1 GPU-h or 10 h (G3), or verifier certifies <10% of docs (G2) — matches TEMPO's reasoning-TTT plateau and Kim et al.'s limited fast-weight utilization.
- Information ceiling: 96.5k epochs over 8192 prompt tokens cannot create bits absent from base+prompt; if gains vanish under strict prefix-only separation or shuffled-prefix controls, TTT was leaking/memorizing evaluation text.
- Verifier validity: held-out certificate score uncorrelated with eval gain, or gated ≤ ungated; then the certificate is noise, not a gate.
- Capability floor: if our 650M base (32.7M tokens) shows no per-task LoRA gain on held-out few-shot rule tasks where Akyürek's 8B shows gains, small-model TTT is a scale-dependent trick, not a gap closer.
- Economics: 24 h/problem x N problems = 24N GPU-h; if shared pretraining gives more BPB per GPU-h across the eval set, per-problem TTT is strictly dominated.
- Support (narrow): positive 10h slope, equal-FLOP beat vs A3, accepted docs generalize and rejected fall back; even then 24h is only ~24x our 1h run, leaving ≥10^2.6-10^3.6x of the stated gap uncovered.

## 7. Verdict

**Likely dead as a general gap-closer; speculative (narrow only) as a per-problem adapter.** TTT/VC-TTT multiplies per-problem inference compute (24 h = 4.34e18 FLOP = 24.1x our entire 4000-step run, 96.5k optimizer steps), and the few-shot TTT literature is real (Akyürek 6x ARC / +7.3 pp BBH with 8B + synthetic fine-tuning + LoRA; TTT-NTP +2.9-4.1 pp RULER with CPT; dynamic eval ~5-10% relative). But three independent facts kill the bold version: (1) arithmetic — 24x is ~1.4 decades against a 10^4-10^5x gap, and per-problem budgets cannot be paid across a corpus; (2) evidence — In-Place TTT benefit largely disappears on real long-context QA (Select-TTT), fast-weight updates are underutilized/amplified updates damage base capability (Kim et al.), reasoning TTT plateaus without labeled recalibration (TEMPO), and our own TTT-Linear prototype already failed its pre-registered synthetic gate; (3) mechanism floor — 650M/32.7M tokens lacks the 8B-level prior that made per-task TTT work, and self-supervision on a fixed prompt adds no new information. Run the pre-registered equal-FLOP experiment before investing further; absent an unexpected G1/G3 pass, close the line.

## References (verified this session via arXiv/abstract/full text unless noted)

Ba et al. 2016 arXiv:1610.06258; Schlag et al. 2021 arXiv:2102.11174; Sun et al. 2020 arXiv:1909.13231; Sun et al. 2024 arXiv:2407.04620; Liu et al. 2026 arXiv:2602.21204; Zhong et al. 2026 arXiv:2608.21308; Zhang et al. 2025 arXiv:2505.23884; Behrouz et al. 2024 arXiv:2501.00663; Behrouz et al. 2025 arXiv:2505.23735 (abstract); Zhao & Jones 2026 arXiv:2601.00671; Feng et al. 2026 arXiv:2604.06169; Ouyang et al. 2026 arXiv:2606.21803; Wu et al. 2026 arXiv:2610.36794; Kim et al. 2026 arXiv:2612.20740; Akyürek et al. 2025 arXiv:2411.07279; Krause et al. 2017/2018 arXiv:1709.07432 and 2019 arXiv:1904.08378; TEMPO arXiv:2604.19295 (abstract); VDS-TTT arXiv:2505.19475 (abstract/snippet); ASCENT arXiv:2610.05303 (snippet); LiST EMNLP 2026 Findings (PDF snippet); local `TTT-LINEAR.md`, `RESEARCH50-memory-weights.md`, `SPEED-FLOPS-LEDGER-2026-12-18.md`, `FUND-learned-objectives-meta.md`, `FUND-inference-search-persistent.md`.

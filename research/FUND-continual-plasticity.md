# FUND continual plasticity: can experience time replace batch compute?

Date: 2026-12-18. Researcher F11. Read-only; this file only. Tags: **MEASURED** (local journal/doc/source), **ESTIMATE** (arithmetic from measured inputs, not profiled), **PAPER** (primary source read; uncertainty stated), **DESIGN** (unrun proposal).

## 1. Thesis

**Strong claim:** a 650M model that keeps learning from an online stream can grow with *experience time* rather than only with pretraining-batch size, if four conditions hold: (i) every interaction produces a dense, verifiable learning signal; (ii) fast per-interaction writes cannot overwrite the slow base; (iii) a bounded echo memory rehearses surprises and old anchors; (iv) dead capacity is reinitialized and consolidation is gated by an external verifier. Under those conditions the binding resource shifts from FLOPs to the *information rate of the stream*, and a day of interaction can buy task competence that static batch training would need far more curated tokens to buy.

**Honest scope:** this cannot close the 10^4-10^5x *general* compute gap. Our card at 9,146 tok/s sees 0.790B tokens and ~96.5k optimizer steps in 24h, only 24x the measured 32.7M-token run and 6.1% of 650M Chinchilla tokens. The defensible bet is narrower: online plasticity can close a large part of the gap on **recurring, verifiable, narrow domains** (10-100x effective sample efficiency [ESTIMATE]) and stop base forgetting, not turn 650M into a frontier general model. Prior world-model/tape/JEPA lines are closed; local TTT-Linear was rejected as a KDA replacement (`TTT-LINEAR.md`); naive sequential fine-tuning already showed catastrophic forgetting (`FORGETTING.md`). Any new mechanism must beat a strong replay baseline, not just a frozen model.

## 2. Arithmetic: what 24h on our card can and cannot learn

### 2.1 Card budget (single RTX 5070 Ti 16 GB, measured point 9,146 tok/s)

| Quantity | 24h value | Basis |
|---|---:|---|
| Tokens processed | **790.2M** | 9,146 tok/s x 86,400 s [ESTIMATE from MEASURED rate] |
| Optimizer steps at 8,192 tok/step | **~96.5k** (96,463) | 790.2M / 8,192; 0.895 s/step gives 96.5k [ESTIMATE] |
| Nominal compute (3.90 GFLOP/tok) | **3.08e18 FLOP** | 790.2M x 3.89783 GFLOP/tok [ESTIMATE from MEASURED ledger] |
| Actual matmul compute (5.49 GFLOP/tok) | **4.34e18 FLOP** | incl. checkpoint recompute/MoE capacity; ledger `SPEED-FLOPS-LEDGER-2026-12-18.md:45,49` [ESTIMATE] |
| Relative to measured 32.768M-token run | **24.1x tokens and steps** | 4000 steps x 8,192; eval BPB 3.869 [MEASURED] |
| Chinchilla 20x = 13.0B tokens for 650M | **6.1% in one day; 16.5 days at 9.1k tok/s** | 790.2M / 13.0B; 30 days = 23.7B [ESTIMATE] |
| If gap is 10^4-10^5x current 32.7M run | after one day still **~415-4,150x short; 1.1-11.4 years** of exclusive card time | 24.1x closes 0.024%-0.24% of the gap; excludes eval/replay [ESTIMATE] |
| If frontier is 10^25 FLOP | 24h = **3.1e-7** of frontier | 3.08e18 / 1e25 [ESTIMATE, broader reference point] |

The 24h budget is 0.79B tokens = 1.22 tokens/param/day [ESTIMATE] and spans ~24 one-hour 4,000-step runs. A 4,000-step 650M training run took ~1h; one day is 24 such runs. Experience time helps only if an interaction token carries far more usable information than a raw web token, or if it is synthetic/rollout/replay filling the GPU.

### 2.2 Interaction stream is slower than the card

At 2,000 tokens per turn, real interaction delivers: 2.88M tokens/day at 1 turn/min, 17.3M at 1 turn/10s, 86.4M at 1 turn/2s [ESTIMATE]. The card can consume 0.790B/day only at ~395k turns/day (batched 2k-token turns) or with self-generated rollouts/replay filling the rest. So "learn from every interaction" is **data-rate bound**, not GPU bound: human interaction uses 0.4-12% of the card (or less). Verified synthetic practice, checker tasks, and replay are mandatory to approach 0.79B tokens/day; raw chat turns cannot.

### 2.3 Information and capacity bound

- Weight storage: 650M params at ~2.17 bits/param export (block0 int4 + ternary rest) = **1.41 Gbit = 176 MB** [ESTIMATE from ledger]. One day of 0.79B tokens at a generous 1 bit/token of *new* learnable information is 790 Mbit = 99 MB; at a realistic 0.1 bit/token it is 10 MB. That is **6-56% of one model's bit capacity per day**, not a multiplier of knowledge. A frontier-class 671B model at 8 bits holds ~5.4 Tbit, ~3,800x more bits [ESTIMATE].
- Therefore broad world knowledge and general reasoning cannot be caught up by streaming; a day is roughly one epoch on the model's own bit budget. What can grow is a compressed *policy/skill* conditioned on a narrow stream, where useful bits per token are high because an outcome/checker labels the sample.
- Local scale points: the fix3 SFT corpus is 1.054M tokens and resolves 3/3 held-out cells [MEASURED `TRAIN-UNDERSTANDING.md:24-30,67`]; 24h is 750x that corpus. But the current base has pass@8 = pass@1 = 6% on the 288-task agent suite [MEASURED `TRAIN-UNDERSTANDING.md:87-90`], so sparse self-practice has no success signal: 94% of 8-sample groups contain no success. Online learning needs teacher/checker-proposed successes at this capability level; raw self-rollouts will not bootstrap.

### 2.4 What is learnable in 24h (bounded estimates)

| Capability class | 24h local stream outcome | Label |
|---|---|---|
| Broad knowledge / general MMLU-style capability | ~0 to +1-2 pts; cannot close 10^4-10^5x gap | ESTIMATE |
| Bounded task/domain adaptation with exact checker (schema, JSON/tool use, local code conventions, user/environment facts) | plausible +5 to +30 pts on supported held-out cells in 10^6-10^8 verified tokens; 24h can traverse hundreds of such tasks | ESTIMATE, conditional on verifier + non-forgetting |
| New reasoning algorithm beyond pretrained base | likely 0 at current 650M base; 650M capacity and 0.79B tokens/day unproven even with verifier | ESTIMATE / PAPER |
| Retention of old domains | frozen base + slots: 0 by construction; naive full-param: destruction (see 2.5); replay 50%: empirically mitigates at LLM scale | MEASURED local / PAPER |

### 2.5 Catastrophic-forgetting bounds and mechanism arithmetic

**Local measurement (warning, not law):** FORGETTING.md, 6.45M model, 2.048M tokens per stage: dense AdamW old-code BPB 1.532 -> 3.602 (**+2.070 BPB**, 135% worse), ternary +1.981, negative backward transfer in every arm; embedding/norm/scale drift is enough even when ternary codes are discrete [MEASURED `FORGETTING.md:8-18,20-26,49-54`]. Our 0.79B-token day is **386x** that per-stage exposure; naively, old domains are destroyed long before 24h [ESTIMATE extrapolation].

- **No mechanism has a global finite forgetting bound** for non-convex nets. EWC adds `(lambda/2) * sum_i F_i (theta_i - theta*_i)^2`; it is a local quadratic penalty using diagonal Fisher, with zero forgetting only as lambda -> infinity (and zero learning). SI, a synaptic-consolidation analogue, uses an online path-integral importance estimate, avoiding task-boundary Fisher, but is still a soft penalty. Neither was validated at 650M LM scale. Cost: 650M fp32 importance = 2.60 GB; int8 = 0.65 GB; current measured peak is 10.07 GiB, so it fits headroom but leaves little else [ESTIMATE from MEASURED peak].
- **Replay is the only mechanism with LLM-scale evidence.** With replay fraction r, new stream tokens/day = `(1-r) * 0.790B`: r=0.25 -> 0.593B; r=0.50 -> 0.395B; r=0.75 -> 0.198B [ESTIMATE]. Papers: TiC-LM reports replay (alpha=1/2) + autoregressive schedules match retraining from scratch at 2.6x less compute on web-scale continual pretraining [PAPER arXiv:2504.02107]; Abbes et al. report 50% replay + Reptile lowest average forgetting across 99M-6B Llama-style CPT with 100B tokens/language [PAPER arXiv:2508.01908]. If non-forgetting requires r >= 0.5, the experience-time claim loses half its new-token budget; if it requires r >= 0.75, the thesis is dead for practical purposes.
- **Fast weights / TTT:** local TTT-Linear prototype at equal 64 KiB state got recall 0.6137 vs 0.6198 for gated delta at 32k tokens; G1 failed by >10 pts; update-rule erosion under consistent overwrites was the binding constraint [MEASURED `TTT-LINEAR.md:102-126,128-146`]. Production KDA already carries O(d^2) recurrent fast state, so a second full TTT state per layer is expensive and was rejected as a KDA replacement. Persistent per-interaction fast *slots* (not per-sequence recurrence) are the untested middle ground.
- **Plasticity loss:** standard deep nets slowly lose the ability to learn in continual settings until they learn no better than a shallow net; continual backprop with random reinitialization of low-utility units is needed [PAPER Dohare et al., Nature 2024]. A 2026 preprint reports the same in GPT-style LMs 5M-314M on multilingual CL, with onset scaling sublinearly with size; larger models delay but do not eliminate it [PAPER/preprint arXiv:2606.24752, not peer-reviewed]. Operational bound: fresh-probe learning slope must stay >=80% of initial; otherwise the run is invalid (kill gate in section 5).

## 3. Primary literature (real sources; uncertainty marked)

| Area | Primary source | What it gives / uncertainty |
|---|---|---|
| EWC | Kirkpatrick et al., PNAS 114(13):3521-3526, 2017; arXiv:1612.00796 | Fisher-weighted quadratic penalty; MNIST/Atari sequential tasks; no LLM-scale proof; Huszar 2018 notes quadratic-penalty caveat [PAPER] |
| Synaptic intelligence | Zenke, Poole, Ganguli, ICML 2017, PMLR 70:3987-3995; arXiv:1703.04200 | Online path-integral importance per synapse; classification CL; soft penalty, not a guarantee [PAPER] |
| Gradient episodic memory | Lopez-Paz & Ranzato, NeurIPS 2017; arXiv:1706.08840 | Episodic memory + inequality constraints on past loss; small vision tasks, needs task descriptors/boundaries [PAPER] |
| A-GEM | Chaudhry et al., ICLR 2019; arXiv:1812.00420 | Single averaged gradient constraint, EWC-like efficiency; still vision benchmark regime [PAPER] |
| Experience replay | Rolnick et al., NeurIPS 2019; arXiv:1811.11682 | CLEAR mixes new experience and small-buffer replay + behavioral cloning; eliminates forgetting in Atari/DMLab; not LM [PAPER] |
| Fast weights | Ba, Hinton, Mnih, Leibo, Ionescu, NeurIPS 2016; arXiv:1610.06258 | Fast associative weights store recent past by outer-product updates; RNN/associative recall; no persistent slow consolidation [PAPER] |
| Fast weight programmers | Schlag, Irie, Schmidhuber, ICML 2021, PMLR 139:9355-9366; arXiv:2102.11174 | Linear attention = additive fast-weight writes; delta-rule correction helps; memory capacity bound [PAPER] |
| TTT layers | Sun et al., ICML 2025; arXiv:2407.04620 | TTT-Linear/MLP 125M-1.3B keep reducing ppl to 32k where Mamba plateaus at 16k; per-sequence hidden model, meta-trained; local KDA-replacement test failed [PAPER + local MEASURED] |
| TTT few-shot | Akyurek et al., arXiv:2411.07279 | Test-time updates on in-context examples with 8B LM: ARC 53.0%, BBH +7.3 pts; temporary adaptation, not continual stream [PAPER] |
| TTT at scale | TTT-E2E, arXiv:2512.23675 (2025 preprint) | 3B/164B-token Transformer + sliding window, next-token TTT; matches full-attention scaling to 128k at 2.7x speed; meta-trained, not our 650M from-scratch regime [PAPER, preprint] |
| Plasticity loss | Dohare et al., Nature 632:768-774, 2024; DOI 10.1038/s41586-024-07711-7 | Standard backprop loses plasticity; continual backprop reinitializes low-utility units; ImageNet/RL evidence [PAPER] |
| Plasticity in LMs | Hernandez-Garcia, Figliolia, Millidge, arXiv:2606.24752 (2026 preprint) | GPT 5M-314M lose plasticity in multilingual CL and even stationary training; sublinear scaling of onset; unrefereed [PAPER, preprint] |
| Time-continual LM | Li et al., TiC-LM, arXiv:2504.02107 | 114 Common Crawl dumps; replay alpha=1/2 + AR matches held-out loss 2.6x cheaper than retrain; domain balance differs [PAPER] |
| Replay + gradient alignment | Abbes et al., arXiv:2508.01908 (2025 preprint) | Llama-family 99M-6B, 100B tokens/language; 50% replay + Reptile best average forgetting; small replay beats model scaling, but model scaling beats high replay [PAPER, preprint] |
| Surprise replay + fast/slow | Hazard et al., SuRe, arXiv:2511.22367 (2025 preprint) | Closest prior art: surprise-prioritized replay + dual fast/slow LoRA merged by EMA; SOTA on CL/LNT LLM fine-tuning, up to +5 pts LNT; our mechanism must beat this family or be a clear step beyond it [PAPER, preprint] |
| Neural test-time memory | Behrouz, Zhong, Mirrokni, Titans, arXiv:2501.00663, NeurIPS 2025 | Neural long-term memory updated by surprise/momentum/decay at test time; >2M context claims; memory module, not full slow-weight consolidation [PAPER] |

Uncertainty summary: CL mechanisms are mostly validated on small classification/RL benchmarks; LLM-scale replay evidence is 2025-2026 preprints and different corpora/scales; no paper studies a 650M ternary+KDA/nvfp4 model learning online from local interactions under a 24h single-card budget. Citation numbers above are read from abstracts/tables, not re-derived.

## 4. New mechanism: Echo-Slot Plasticity (ESP)

**Design:** freeze the 650M base theta0 and expose a small bank of `K=8` low-rank adapter **slots** (rank r=4 on two sites per block, 15 blocks x 2 x 2 x 4 x 1,280 = **307k params/slot**, 2.46M total = 0.38% of base) [ESTIMATE]. Each slot has a key vector and a role gate. Inference routes to the top-1 slot when key similarity passes a gate; gate=0 reproduces the base exactly. Online writes go only to a slot. A bounded **echo cache** (verified events, <=64 MiB) supplies rehearsal and verification; **gradient echo memory** stores per-slot anchor-gradient sketches: a candidate slot gradient `g` is projected off the cached anchor echo `e_k` when `g . e_k < 0` (A-GEM-like in slot space, not raw task replay), and slow consolidation gradients are projected the same way against base-space echoes. When slots fill, a gated slow consolidation may distil selected slots into a checkpointable base update; otherwise the least-useful slot is evicted and randomly reinitialized (continual-backprop analogue inside the slot bank). Every commit uses existing checkpoint/resume; int8 EMA is the slow reference and serving copy, never a hidden second trainable model. AdamW8Bit trains slots; `grad-EF` is briefed but no source match was found in `train/src`, so it is not budgeted until located.

**Why new enough to test:** SuRe already combines surprise replay with fast/slow LoRA EMA; GEM/A-GEM already project gradients; fast weights/TTT already write online; memory-weights already wrote FFN rows. ESP's distinct contract is *reversible, externally verified, slot-isolated writes on a frozen ternary base, with echo-subspace projection and random slot reinit*. It is a design-level combination, not a new primitive. If it cannot beat 50% replay in the experiment below, the simpler baseline wins.

**Invariants (machine-checkable):**
- **I1 base integrity:** base parameter checksum unchanged during the fast loop; every slow consolidation commit writes old/new hashes. Gate=0 output equals base bit-for-bit on a fixed batch (`max |delta logit| = 0`).
- **I2 bounded state:** slots <= 1% of base params (<=6.5M); echo cache <=64 MiB; optimizer step/slot-write counters advance exactly with processed tokens; peak VRAM <=15 GiB (current base peak 10.07 GiB).
- **I3 reversible acceptance:** every slot write is evaluated by the independent verifier; reject means slot is zeroed/restored exactly. Acceptance requires target held-out gain >= delta and old-anchor BPB regression <= +0.005 vs pre-write; otherwise discard.
- **I4 routing is causal:** no-slot/gate=0 ablation restores base exact; shuffled-key ablation collapses target gain to within 1 pt of frozen baseline (proves gain is routed, not leakage).
- **I5 plasticity:** each epoch, a fresh 200-step probe task must retain >=80% of the initial checkpoint's loss-drop slope; dead/rejected slot fraction triggers random reinit and is logged; a slot cannot be reinitialized while it is the only active slot for an anchor family.
- **I6 checkpoint/resume:** save/load mid-stream round-trips base hash, slot bank, router keys, echo cache metadata, counters, and optimizer state bit-identically (extend existing checkpoint/resume tests).
- **I7 no hidden data path:** all training tokens come from the declared stream; no future-block or held-out tokens enter any update; verifier reads a separate frozen probe.

**External verifier:** a separate read-only process/script (design target `tools/esp_verify.py`, not claimed shipped) runs after every accept/consolidation and at block end: computes old-anchor BPB on 32 fixed 4,096-token windows, new-task exact-match with existing checkers on held-out cells, fresh-probe plastic slope, base hash, counters, and peak memory. Commit is rejected unless all pass. The verifier never trains and never calls the model's own judge.

## 5. Decisive cheap experiment on our card (<=50 GPU-h)

**Pre-flight (CPU, <1 CPU-h):** implement slot/router/verifier invariants and run byte-level unit probes plus a 10M-token stream on a small existing checkpoint to catch leakage and counter bugs. No GPU used until I1-I7 pass.

**Primary run (single 650M, existing 4,000-step checkpoint at eval BPB 3.869, one seed):**
- Stream: one epoch of the local `train/data-pretrain-bound/train.bin` supply, **319.8M tokens** = 39,037 steps at 8,192 tok/step, split into 8 blocks of ~40M tokens, each mixing local text slices with deterministic verified checker tasks from the agentic harness/generators so total stays 319.8M (held-out families/cells disjoint; no held-out leakage). Example protocol: blocks 1-2 task family A; 3-7 new families B-F; block 8 return to A plus new H. Old anchor = fixed held-out local-text windows + held-out cells of A; target = held-out cells of B-H [DESIGN].
- Arms (identical stream order/tokens; no per-arm LR tuning; pre-register one continuation LR): **A** frozen base + in-context only (forward-only); **B** naive full-param online AdamW8Bit; **C** full-param 50% replay baseline (strongest published simple baseline); **D** ESP with <=25% echo replay, slots, verifier.
- Cost: 0.3198B / 9,146 tok/s = 9.72 GPU-h per full-step arm; B+C+D = 29.2h, A forward-only cheaper (~3h), plus eval/verifier <=5h: **~37-40 GPU-h**, inside 50 [ESTIMATE from MEASURED rate]. Peak memory of D must stay <=15 GiB.

**Pre-registered gate (all required for D):**
1. **Target:** D beats A by >=5 percentage points exact-match (or >=0.05 BPB on new-block held-out text) on >=3 of 4 new task families, with n>=500 held-out items/family and item-bootstrap 95% CI excluding 0.
2. **Retention:** D old-anchor BPB regression <= +0.010 vs initial checkpoint and no old task regresses >2 pts; D must satisfy retention at <=25% echo replay (if it needs >25% replay, the experience-time thesis fails).
3. **Comparator:** D new-task accuracy >= C (50% replay) by 2 pts at matched old-anchor BPB (+/-0.01), or matches C while using >=2x fewer old-replay tokens.
4. **Plasticity:** final fresh-probe 200-step loss drop >=80% of initial checkpoint's drop; dead-slot fraction after reinit <=50%; I1-I7 pass; step time <=1.10x base (or <=1.15x with documented profile), peak <=15 GiB.
5. **Harness sanity:** B must show old-anchor BPB regression > +0.05 (else the stream is too easy or forgetting is not reproduced and no conclusion is allowed).

**Kill criterion:** kill ESP if D fails target gain (<2 pts / <0.02 BPB over frozen), fails retention by >+0.02 BPB, loses to C at matched retention by >1 pt, fails plasticity (<60% fresh-probe slope), or needs >25% replay. Kill online weight plasticity at 650M in current form if no arm beats frozen A after 0.32B tokens on any task while B reproduces forgetting. If D passes, confirm with 3 seeds on 191M (25,340 tok/s measured, 0.32B = 3.5h/arm) and only then spend another 650M seed (~10h/arm); do not claim from one seed.

## 6. Falsification

The thesis is falsified if any of these is observed, not just if D loses:
- **Context, not plasticity:** frozen base + context/retrieval matches D at matched tokens; then online weight writes add nothing over working memory and the mechanism is unnecessary.
- **Forgetting is unavoidable:** at <=25% replay, old-anchor BPB rises >+0.02 or old task accuracy drops >5 pts; then stability requires stronger isolation/verification, not replay ratio, and if no isolation works the thesis fails.
- **Verifier artifact:** shuffled-key/no-slot ablation retains the gain, or gain appears only on training cells/future-block leakage; mechanism invalid.
- **Plasticity collapse:** fresh-probe learning slope falls below 60% with reinit, or reinit erases the task gains; then stability-plasticity is not broken.
- **Data-rate contradiction:** with real interaction rates (2.9-17M tokens/day for human turns), the measured gain requires synthetic fill; then "learns from every interaction" is not the cause of the gain, the generator is.
- **No broad transfer:** all gains are narrow checker cells and old/new general BPB is unchanged; "close large part of frontier gap" is falsified even if the narrow mechanism works.

## 7. Honest verdict

Continual plasticity is the right lever for **adaptation and retention**, not for closing the **general capability** gap. In 24h our card gives 0.79B tokens, ~96.5k updates, and 3.08e18 nominal FLOP: 24x the measured point, 6.1% of 650M Chinchilla tokens, and still ~415-4,150x short of a 10^4-10^5x frontier gap (1.1-11.4 years at today's rate). One day can rewrite only a fraction of the model's own bit capacity, so broad knowledge and general reasoning will not emerge from the stream. What can plausibly grow with experience time is a bounded set of verified task policies and local facts, at maybe 10-100x sample efficiency, while the frozen base preserves the rest.

The most likely failure is not convergence; it is **silent forgetting plus plasticity loss**: local sequential fine-tuning already lost +2 BPB on an old domain in 2M tokens, and published LLM evidence on plasticity loss says scale delays but does not remove the problem. ESP is a testable bet that freezes the base, makes writes reversible and externally verified, and randomizes dead capacity. Closest prior art SuRe already shows surprise replay + fast/slow EMA helps LLM continual fine-tuning; ESP must beat a 50% replay baseline at <=25% replay in the 37-40 GPU-h run to earn adoption. Until that gate passes, the recommendation is: do not redirect pretraining budget to "online every interaction"; build a verified stream and run the cheap kill test first.

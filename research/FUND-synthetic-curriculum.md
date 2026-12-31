# FUND-synthetic-curriculum: a verifier-gated counterfactual frontier factory

Date: 2026-12-18. Researcher F05. Read-only survey; no GPU, no git, no code edits.
Tags: **MEASURED** (given or repo file), **PAPER** (primary fetched), **PAPER-2°** (secondary/repo summary, not re-fetched), **ESTIMATE** (arithmetic shown), **DESIGN** (unproven proposal).

## 1. Thesis

A synthetic curriculum multiplies effective tokens only when each supervised token is a
checker-verified decision that is new information to the learner, and when the next example is
chosen at the learner's measured competence boundary. Our prior factory failed the first test:
fixed small sets were repeated to train loss 0.000, answer-conditioned gold traces teach
template emission rather than search, and pair consistency was 22% against an 80% gate. It
never implemented the second test, a live probe loop. The proposed mechanism, Frontier
Counterfactual Self-Training (FCST), generates fresh minimal counterfactual task pairs, emits
goal-blind search traces with local step checkers, accepts current-policy traces or solver
prefix repairs, masks non-decision boilerplate from loss, and steers each family's difficulty
so probe pair accuracy stays in [0.2, 0.8]. **Falsifiable claim:** on the 650M checkpoint at a
5% synthetic pretrain share, FCST lifts fresh unseen-combination pair consistency from 22% to
>=80% and real heldout BPB by >=0.01 versus real-only at equal tokens; otherwise the
synthetic-curriculum thesis is killed at this scale. A 10^4x multiplier is not a serious
target: clean literature supports roughly 1.2-10x, not 10^4x, and our 32.7M-token / BPB 3.869
point leaves no room for an automatic 10^4x effect in the data we have actually trained on.

## 2. Arithmetic

### 2.1 Measured anchors

- Model: 649,638,543 params (15L d1280, KDA:GQA 2:1, ternary+nvfp4), 9146 tok/s, 3.9 GFLOP/token nominal, 32.7M tokens seen, eval BPB 3.869 [MEASURED, prompt and SPEED-FLOPS-LEDGER 2026-12-18].
- Local corpus: 319,775,678 unique tokens = 0.492 tok/param; 2.5% of a 20 tok/param budget [MEASURED BEST-DATA.md; ratio ESTIMATE].
- Current exposure: 32.7M / 649.6M = 0.050 tok/param; ~397x short of 20 tok/param [ESTIMATE].
- GPU rate: 9146 tok/s * 3.9e9 FLOP/token = 3.57e13 FLOP/s nominal; one GPU-month (2.592e6 s) = 23.71B tokens = 9.25e19 FLOP [ESTIMATE from MEASURED rate].
- Chinchilla 20 tok/param = 12.99B tokens = 1.420e6 s = 16.44 days = 394.6 GPU-h [ESTIMATE].
- Single-process tokenizer encode = 152,442 tok/s [MEASURED NEXT-MODEL-DATA.md:75], 16.7x the training consumption rate; 48 shards at linear ideal = 7.32M tok/s (18.97T tokens/month, not a bottleneck; sharding untested) [ESTIMATE].

### 2.2 Generation throughput on 48 EPYC threads

| pipeline | tokens/s | basis |
|---|---:|---|
| tokenizer, 1 process | 152,442 | MEASURED encode benchmark |
| tokenizer, 48 processes ideal | 7,320,000 | ESTIMATE linear shard |
| oracle render+execute+checker, 1 stream | 4,000-6,000 | MEASURED 9.2-9.4 docs/s * 400-628 tok/doc (sort/edit) |
| simple procedural factory, 48 threads | 20,000-90,000 | ESTIMATE: ideal 48*4-6k=180k, derated 2-9x |
| Reasoning Core suite, 48 Xeon threads | 19,300 | PAPER: 5B tokens in ~3 days, solver-heavy |
| 650M training consumption | 9,146 | MEASURED |

Generator cost is CPU-bound, not FLOP-bound: local procedural work is roughly 10^5-10^8 CPU
instructions/token versus 3.9e9 GPU FLOP/token training [ESTIMATE]. At a conservative 1-3 TFLOP/s effective, one 48-thread month is 2.6-7.8e18 CPU FLOPs, 3-8% of the 9.25e19 GPU-month [ESTIMATE]. One month of 48 threads at
20k-90k tok/s buys **52B-233B submitted tokens** (50B at the solver-heavy 19.3k tok/s)
[ESTIMATE]. Dedup/filtering cuts that: prior oracle keep rates were 18.9% (sort) and 3.0%
(edit), so budget effective-unique tokens, not submitted tokens (1.6B-44B if those keep rates
generalize; unverified) [MEASURED keep rates, ESTIMATE extrapolation]. Compare an LLM teacher:
Cosmopedia generated 25B tokens for >10k H100-hours = ~2.5M tokens/H100-h [PAPER-2° dataset
card]; 48 CPU threads at 20k-90k tok/s make 72M-324M tokens/hour, 29-130x that per machine-hour,
but only for narrow procedural domains, not textbooks.
On-policy trace generation is the real cost and is GPU, not CPU: a forward pass is ~0.25-0.33
of training FLOP/token [ESTIMATE from the FLOP ledger]. At a 5% synthetic share and acceptance
rate p=0.3-0.5, sampling 2-3x accepted tokens adds ~3-6% training compute; at a 30% share it
adds ~15-40%. CPU generation is cheap; GPU rollouts are not.

### 2.3 What tokens-per-param points cost

At 9,146 tok/s, reaching Chinchilla 20 tok/param (12.99B tokens) takes 16.44 days of GPU. An
effective-token multiplier M reduces the actual tokens needed to 12.99B/M:

| multiplier M | actual tokens for 20 tok/param | GPU time | note |
|---:|---:|---:|---|
| 1x | 12.99B | 16.44 d (394.6 h) | local corpus repeated 40.6x |
| 2x | 6.50B | 8.21 d (197.2 h) | plausible upper end if mechanism works |
| 5x | 2.60B | 3.29 d (78.9 h) | optimistic for clean synthetic |
| 10x | 1.30B | 1.64 d (39.5 h) | thesis target, unproven at 650M |
| 100x | 130M | 3.95 h | no clean evidence at any general pretraining scale |
| 10^4x | 1.30M | 142 s | would make current 32.7M real tokens worth 327B; inconsistent with BPB 3.869 |

The economic case is the idle 48 CPU threads: one CPU-month produces 2.2-9.8x the tokens a
GPU-month consumes at 20k-90k tok/s, so a 2-5x multiplier saves 8-13 GPU-days for 1-6 CPU-days
of generation. That is worth one bounded gate, not a campaign.

## 3. Primary literature (honest numbers)

| source | setting | reported effect | limit / uncertainty |
|---|---|---|---|
| Gunasekar et al., Textbooks Are All You Need, arXiv:2306.11644 (2023) | phi-1 1.3B, <7B unique tokens, ~8 passes/51B seen | HumanEval 50.6%, MBPP 55.5% | Not a clean token multiplier. Table 3: similar problems 81.7% vs StarCoder-Prompted 57.7%; non-similar 26.9% vs 29.0%, so the lead is concentrated in benchmark-adjacent problems (PAPER). |
| Eldan & Li, TinyStories, arXiv:2305.07759 (2023) | <10M models, GPT-3.5/4 child-vocabulary stories | coherent stories at tiny scale | Narrow restricted world; no general pretraining multiplier (PAPER). |
| Cosmopedia dataset card/blog (2024) | 25B synthetic tokens, Mixtral-8x7B teacher | usable open synthetic corpus; cosmo-1B beats TinyLlama on some benchmarks, below Phi-1.5 | >10k H100-h generation; LLM-teacher cost; textbook-only mixed evidence (PAPER-2° grey). |
| Kang et al., Demystifying Synthetic Data in LLM Pre-training, EMNLP 2025, arXiv:2510.01631 | >1000 LLMs to 3B, to 200B tokens, ~70k-100k A100 GPU-h | 1/3 rephrased + 2/3 natural gives 5-10x speedup to same val loss at larger budgets; optimal mix ~30% for rephrased; rephrased alone not faster; textbook-only worse; generators >~8B not better | Speedup is conditional on large natural-data budgets and rephrased data; pure synthetic risks collapse (PAPER). |
| Yu & Xiong, SynPro, COLM 2026, arXiv:2605.17849 | 400M/1.1B/2B, 10% Chinchilla DCLM; RL-trained rephrase/reformat generators | 3.4-5.2x effective tokens vs repetition (up to 8.6x at 400M/15%); 3.0x vs RePro; beats unique oracle at 1.1B/2B | Baseline is repetition, not unique data; needs a trained generator and data-bound organic corpus (PAPER). |
| DatologyAI, Beyond Web, arXiv:2508.10975 (2025) | industry synthetic pretraining pipeline, 1B-8B, 180B tokens | up to 7.7x faster than RedPajama, 2.7x vs Nemotron-Synth; 3B/180B beats 8B/180B Cosmopedia | Preprint/industry, pipeline details and independent replication uncertain (PAPER, medium confidence). |
| Yang et al., Synthetic Bootstrapped Pretraining, ICLR 2026, arXiv:2509.15248 | 3B/6B, up to 1T tokens | 43-58% (up to 60%) of QA gain from an oracle with 20x more unique data; beats repetition | Needs a relation synthesizer trained on the corpus; not a 20x multiplier (PAPER). |
| Kim et al., Synthetic Megadocs, arXiv:2603.18534 (2026) | 300M, 200M unique tokens, 32 rephrases | 1.48x data efficiency; 1.80x with megadocs | Small scale; rephrasing/stitching, not procedural reasoning (PAPER). |
| Jiang et al., Procedural Pretraining, ICML 2026, arXiv:2601.21725 | up to 1.3B, 10.5B tokens, front-loaded Dyck/SET/ECA | 0.1-0.3% procedural warmup reaches same loss with 55/67/86% of C4/CodeParrot/DeepMath tokens (1.16-1.82x fewer); NIAH 10%->98% with Dyck | Procedural data is formal-language tokens, not search traces; effect not monotone in amount; no elapsed-time accounting (PAPER). |
| Lacombe et al., Reasoning Core, arXiv:2603.02208 (2026) | 28 procedural tasks, external solvers, difficulty knob; 56M/68M models on 0.5B + r*0.5B tokens | best r=0.5 (1/3 symbolic) improves PlatinumBench answer NLL, slight LM validation gain; 10M/5B pretrain tokens generated in ~3 days on 48 Xeon threads | 80% level 0; no adaptive learner loop; no RLVR results; <100M scale, NLL not accuracy (PAPER). |
| Kabra et al., Learning from Synthetic Data Improves Multi-hop Reasoning, ICLR 2026, arXiv:2603.02091 | rule-generated fictional multi-hop tasks, 0.6B-4B models | RL with outcome/verifiable reward transfers to real QA; **SFT on synthetic solution traces fails to generalize to real-world** | Strong warning against gold-trace CE; RL setting, not pretraining (PAPER). |
| Singh et al., ReST^EM, TMLR 2024, arXiv:2312.06585; Zelikman et al., STaR, NeurIPS 2022, arXiv:2203.14465 | PaLM-2; GPT-J | self-generated, feedback-filtered rationales beat human-data SFT on MATH/APPS (MATH +5.9/+6.3 pts); STaR CommonsenseQA 72.5% vs 73.0% for 30x larger | Needs verifiable feedback or answer hints; gains saturate after ~2 iterations; post-training, not pretraining (PAPER). |
| Curriculum nulls: Zhang et al. arXiv:2506.11300; Mordig et al. arXiv:2603.27226 (as reviewed in RESEARCH50-curriculum.md) | 0.5B/10B; SFT+GRPO with true difficulty | classical ordering gains mostly early/warmup (+3.5% max); true-difficulty sequencing no robust advantage over random | Not evidence against *generating* harder/paired data; do not sell static reordering (PAPER-2°). |
| Yang et al., ZPD Detector, arXiv:2601.10986 (2026) | data selection via IRT capability-difficulty alignment | selects samples near predicted p=0.5 | Abstract only; code/data unreleased; SFT selection, not pretraining-scale proof (PAPER, low confidence). |

Bottom line: the defensible literature band is **1.2-2x** general data efficiency from tiny
procedural warmup or megadocs, **5-10x** only for rephrased synthetic mixed into large natural
web budgets, and **3-8x vs weak baselines** (repetition/open web) at best. No clean 10^4x.

## 4. NEW mechanism: Frontier Counterfactual Self-Training (FCST)

Why the prior factory failed, concretely: (a) 1,200-2,400 instances/family repeated over 2,400
steps x 32 = train loss 0.000, so the tiny 1.86M model memorized instances (LOGIC-GAMES.md);
(b) gold traces were answer-conditioned artifacts (assignment/certificate before checks), so
search was never supervised; (c) fixed difficulty and unseen-token compositional splits
confounded grounding with search; (d) static synthetic mixes at 5%/20% were not selected
against the learner's boundary.

**Mechanism (DESIGN):**
1. **Minimal-pair instance.** For a procedural family, generate x; apply one registered edit delta (flip a premise/literal/operand) to get x'; run the deterministic solver on both. Keep the pair only if independent checkers verify both outputs and the edit changes the verified outcome at one decisive step. Pairs are separate training documents, never one concatenated prompt.
2. **Goal-blind search trace.** Log the actual search execution, not a proof reconstructed from the answer: state, legal candidates, chosen step, forced propagation, dead end or backtrack, then final answer last. Canonical tie-breaking makes one trace per instance; every step is locally replayable from the input and earlier steps. Twin trace is recomputed from x'. The answer token never precedes the search; final-answer loss weight <=0.25.
3. **On-policy rollout and prefix repair.** The current policy samples traces for fresh pairs. The step checker accepts fully valid policy traces. On a failed prefix, the deterministic solver appends a legal continuation from the model's valid prefix up to the first illegal step, replacing the suffix with the goal-blind continuation. This is DAgger for search, not STaR-style answer rationalization. Accepted and repaired traces are checked again before entering the stream.
4. **Frontier controller.** On a fresh, hash-disjoint probe set per family x difficulty dial, measure full-pair trace success and single-twin success every ~50M training tokens. Resample or shift the dial so pair success stays in [0.2, 0.8]; raise difficulty only after two consecutive high readings; drop saturated cells. Never train on probe instances; never reuse an instance hash (one pass).
5. **Mix as a staged slice.** Test at 5% of pretrain tokens (the prior negative share); if viable allow 0.1-1% procedural warmup plus up to 20-30% during the low-LR anneal, with the real corpus always majority. Synthetic-only pretraining is excluded by the literature.

**Invariants:**
- I1 Twin check: exactly one registered input edit; both outcomes independently verified; outcome or decisive step differs; otherwise reject.
- I2 Step soundness: every trace step replayed by a checker that does not import the generator solver; final answer checked by brute-force/independent solver.
- I3 No answer-conditioning: trace generation has no access to the target answer; answer loss weight <=0.25 and emitted after the trace; prompt/shared boilerplate masked from loss; only decision tokens and verified answer are supervised.
- I4 Freshness and split: instance hash unique per run; probe/eval hash-disjoint; compositional eval holds out combinations, not vocabulary tokens; n-gram contamination check against eval.
- I5 Boundary: each active family cell's probe pair accuracy in [0.2, 0.8]; no training on cells outside band except a small seed warmup.
- I6 Transfer guard: equal-token real-data control; promotion requires real heldout BPB and no domain regression >2 pts; synthetic-only accuracy is never sufficient evidence.

**External verifier (independent of the factory):** reimplement the task semantics from the
spec in a separate checker; fuzz on 10k instances and mutants (delete a step, wrong rule id,
wrong citation, flip answer); require 0 false accepts/rejects; regenerate/compare final answers
by a second method (brute force, truth table, or independent DPLL for small n); log every
accepted trace hash and check inputs/answers against heldout n-grams.

**Novelty, honestly:** components exist (STaR/ReST, DAgger, ZPD selection, minimal pairs,
procedural pretraining, Reasoning Core solvers). New here is the closed loop: minimal pairs +
goal-blind search traces + on-policy prefix repair + frontier difficulty + decision-masked loss,
tested against the prior factory at the same 5% share and scale. If the control matches it, the
claimed novelty is dead.

## 5. Decisive cheap experiment (<=50 GPU-h)

**CPU pre-gate (before any GPU):** implement one family, e.g. ENT syllogisms with forward
chaining closure (prior pair consistency 22%) plus one arithmetic/derivation family. Audit 10k
pairs, mutant rejection, 0 heldout overlap. Kill if verifier disagreement >0 or effective
generation <5k tok/s; stop before GPU.

**GPU test (after Phase 0 releases GPU0):** fork the 650M checkpoint (32.7M seen, BPB 3.869)
into 3 arms, 400M tokens each, same optimizer/LR schedule and same real stream:
- **R**: 100% real local corpus (400M seen, 1.25 epochs).
- **G**: 95% real + 5% prior factory (fixed difficulty, single instances, answer-conditioned gold traces, standard CE; no pairs, no frontier, no rollouts).
- **M**: 95% real + 5% FCST (paired, goal-blind search traces, on-policy rollout/prefix repair, frontier dials, decision-masked loss).

Budget: 3 x 400M = 1.2B tokens / 9146 tok/s = 36.4 GPU-h. M rollouts: 20M synthetic tokens at
p=0.3-0.5 = 40-67M generated tokens, ~0.7-1.5 GPU-h at 15-25k tok/s forward plus probes/evals
<=2 GPU-h. Total ~39-40 GPU-h, leaving margin under 50.

**Pre-registered gate (after 400M tokens, weights reloaded):**
- Primary generalization: on fresh unseen-combination ENT pairs (n>=300, seen tokens, held-out combos, in/one-step-above frontier band), M pair consistency >=80% and trace-valid exact >=80%, with M >= G + 20 pts; G must fail the 80% gate to make the comparison meaningful.
- Primary transfer: real heldout BPB M <= R - 0.01 (no domain regression >2 pts); G vs R reported, expected neutral/worse.
- Both gates must pass. Ambiguous (within 0.005 BPB of the threshold) counts as FAIL; no post-hoc seed extension or threshold tuning. If time remains, run the CPU verifier audit; do not add another arm.

**Kill criteria:** stop at 200M-token midpoint if M probe pair accuracy <40% or <G+10 pts, or
if synthetic train loss <0.05 while probe pair accuracy <0.5 (memorization signature), or if M
real BPB is worse than R by >0.02. Stop immediately on any verifier disagreement or checker
shortcut. At 400M, failing either primary gate closes FCST at this scale; do not relaunch with
tweaked thresholds without a new mechanism.

## 6. Falsification

- M fails pair gate: minimal-pair goal-blind traces + frontier do not install search at 650M within 400M tokens; prior failure is not fixed by mechanism alone.
- M passes synthetic pair gate but fails BPB <= R - 0.01: synthetic is a narrow-domain toy, no real effective-token multiplier; the "generalizes" claim is false.
- G matches M on pair accuracy: pairs/frontier/rollout add nothing over gold traces; kill the novelty claim and keep only the cheapest baseline.
- Train loss collapses to ~0 while probe stays at chance: memorization, not procedure.
- Gain appears only at >30% synthetic share or with real-domain regression: distribution narrowing/model collapse, not a multiplier.
- A clean 10^4x result would require beating the literature by 3-4 orders of magnitude; the arithmetic in section 2.3 and BPB 3.869 at 32.7M seen already argue against it.

## 7. Honest verdict

The 10^4x thesis is false as stated. Peer-reviewed evidence supports realistic multipliers of
~1.2-2x for cheap procedural warmup/megadocs and conditional 5-10x for rephrased synthetic
mixed with large natural-web budgets; the 7.7x and 3-5x figures compare against repetition or
open web, not unique-data Chinchilla. Our 650M point is ~397x under 20 tok/param (0.050
tok/param, BPB 3.869); spending 16.4 GPU-days on the best real mix is the baseline, not a
fallback. FCST is worth one <=40 GPU-h test because it directly retests the measured 5%
synthetic negative with frontier-tracked counterfactual search traces and an independent
verifier, and because the CPU factory's 20-90k tok/s is enough to feed it. If the gate fails,
close synthetic-data multiplication and spend the GPU-days on real tokens. If it passes at 5%,
scale only to a matched 13B-token anneal test, never straight to synthetic-only.

## Sources

arXiv:2306.11644 (phi-1); arXiv:2305.07759 (TinyStories); arXiv:2510.01631 (Demystifying);
arXiv:2605.17849 (SynPro); arXiv:2508.10975 (Beyond Web); arXiv:2509.15248 (SBP);
arXiv:2603.18534 (Megadocs); arXiv:2601.21725 (Procedural Pretraining); arXiv:2603.02208
(Reasoning Core); arXiv:2603.02091 (Kabra et al.); arXiv:2312.06585 (ReST^EM); arXiv:2203.14465
(STaR); arXiv:2601.10986 (ZPD Detector); Cosmopedia dataset card/blog (2024). Local anchors:
train/research/SPEED-FLOPS-LEDGER-2026-12-18.md, NEXT-MODEL-DATA.md, BEST-DATA.md,
LOGIC-GAMES.md, CICADA-GAMES.md, DECOMP-GAMES.md, ABSTRACT-PUZZLES.md, TRAIN-UNDERSTANDING.md,
RESEARCH50-curriculum.md.

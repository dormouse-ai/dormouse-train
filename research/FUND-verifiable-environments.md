# FUND - Verifiable environments: unlimited signal or another dead end?

Researcher F12, 2026-12-18. Read-only brief; no runs, no GPU. Tags: **[MEASURED]** repo/prompt/journal fact; **[ESTIMATE]** arithmetic from measured inputs; **[PAPER]** published primary source; **[DESIGN]** proposal, unproven.

## 1. Thesis paragraph

Verifiable environments are the only practical source of correct-by-construction reasoning signal that needs no human labels, and the verifier itself can run at ~zero FLOPs on 48 EPYC threads. The strong thesis ("unlimited correct signal at ~zero FLOPs; a small model self-improves indefinitely; the data wall disappears") is false as written: verification is cheap, but trajectory generation and learning are not, and frontier labs already run the same loop with 10^4-10^5x more compute. The defensible narrow thesis: a mechanism that keeps every problem group learnable and converts verifier failures into local credit assignment can buy a real, bounded skill gain inside cheap executable domains on our card in 24-50 GPU-h. It will not close the frontier gap and may not transfer outside the generator's support.

## 2. Prior environment experiments: common failure mode

All prior gates failed [MEASURED]. The verifier was not the missing piece; most prototypes had exact checkers already.

| Line | Best measured result | Binding failure |
|---|---|---|
| Logic v1-v3 | ENT rand 56% ~= majority 50%, comp 46.7-51.7%; SAT rand 25-36%, comp 1.7-2%; KK <=4%; ENT/SAT traces valid|correct 0-38%; certs 0-29.9% rand, 0% comp | 1.86M-param from-scratch LM, 1200-2400 steps; train loss 0.000, eval at/below majority; trace syntax copied, verdict search absent (`train/research/LOGIC-GAMES.md:14-31`) |
| Cicada v2-v6 | S1 0.813; XOR 0.604; v5 pointer KEY 0.993 but OUT 0.000; ROT/VIG collapsed 0.000 | copy/pointer interference; single-token slips; no downstream S2/S3 trained (`CICADA-GAMES.md:18-35`) |
| Decomp L1-L8 | L5 compile 0.958, behaviour 0.000, immediate exact-seq 0.000, per-pos 0.236; repair 300 steps still 0.000 | grammar/templates memorized (TF 0.988), constants and semantics not copied; 10x data fixed syntax only (`DECOMP-GAMES.md:204-226`) |
| Chess / Sudoku | Chess legal-masked top1 0.343 vs heuristic 0.410; mate-in-2 0/220; Sudoku exact 0/800; loop pass curve flat | ranking/propagation not installed at 500 / 120 CPU steps; loop never engages (`train/research/CHESS.md:22-30`, `SUDOKU.md:7-15`) |
| Abstract puzzles | 5000 GPU steps: seen 0.62-0.65 exact, heldout families 0.000 | more steps alone do not create rule transfer (`RESEARCH50-games-curriculum.md:20`) |
| RLVR / world model / 2048 | RLVR pass@1 34%, pass@8 gap 0 [MEASURED, prompt]; counterfactual world model FAIL; RealGame only narrow Aim pointing, no 2048 policy | no group variance => zero advantage; sparse counterfactual credit; task capture/throughput |

**Common failure mode: dead-group credit assignment plus copy/procedure substitution.** A binary outcome tells the model "wrong", not which decision to change. When pass@1 = pass@8, or p < 0.05, 66-92% of k=8 groups contain no success and GRPO gets zero advantage. Conversely, with a finite answer-conditioned set and a tiny from-scratch model, CE reaches train loss 0 by memorizing instances and emits fluent template/certificate syntax while heldout exact behaviour is 0. Search cannot be learned from groups that never succeed. The repair attempt in DECOMP was only 256 examples and still outcome-only.

## 3. Arithmetic on 48 EPYC threads and the 5070 Ti

Measured anchors: 649.6M params, 9,146 tok/s, 0.895 s/step at 8,192 tok/step, peak 10.07 GiB [MEASURED]. One day = 790.2M tokens; 30 days = 23.69B tokens if the GPU is saturated [ESTIMATE]. That is 1.85x our whole 0.32B local corpus in token-equivalents, but it must be split between rollouts and weight updates.

Assume rollout fraction f=0.5 of GPU token budget, attempt length L=1024 tokens, k=8 samples/problem, in-band pass@1 p=0.25-0.5 [DESIGN]. Then:
- total attempts = 0.5 * 790.2M / 1024 = 385,846/day = 11.58M/month [ESTIMATE].
- problem groups at k=8 = 48,231/day = 1.45M/month [ESTIMATE].
- accepted verified trajectories = attempts * p = 96,462/day = 2.89M/month at p=0.25; 5.78M/month at p=0.5 [ESTIMATE].
- accepted token mass = f * p * 23.69B = 2.96B tokens/month at p=0.25; 5.92B at p=0.5 [ESTIMATE].

| attempt length L | attempts/day (f=.5) | k=8 groups/month | accepted traces/month, p=.25 | accepted tokens/month, p=.25 | live k=8 groups, p=.25 |
|---:|---:|---:|---:|---:|---:|
| 1024 | 385,846 | 1.45M | 2.89M | 2.96B | 90.0% |
| 4096 | 96,462 | 0.36M | 0.72M | 2.96B | 90.0% |

Accepted token mass is independent of L at fixed f and p; accepted trace count scales as 1/L. At balanced f=p/(1+p)=0.8 (p=.25) the ceiling is 4.63M accepted traces/month and 4.74B accepted tokens/month, with 4.74B tokens left for training [ESTIMATE]. Live-group rate = 1 - p^8 - (1-p)^8: 90% at p=.25, 33.7% at p=.05, 7.7% at p=.01. That last number is the measured gap-0 failure and the reason a servo is required.

CPU supply is not the bottleneck for cheap exact environments [MEASURED anchors + ESTIMATE scaling]:
- DECOMP: 1,500 binaries / 40.5 s on 4 gcc workers = 37/s; linear 48-thread ~444/s [MEASURED, ESTIMATE].
- Sudoku: ~8,000 puzzles / 35.7 s = ~224/s [MEASURED].
- Chess Stockfish depth-10 labeling: 37.4 pos/s at 2 threads = ~900/s at 48 threads [MEASURED, ESTIMATE]; constructive mate-in-2 yield 220/5,399 = 4.1%.
- Pure Python/logic/finite-DSL generation + exhaustive check: 10^2-10^4 admitted problems/s aggregate [ESTIMATE, conservative].
- GPU consumes only 1.12 groups/s at L=1024,k=8 (0.28/s at L=4096), so CPU is 100-1000x faster. Monthly admission at 100/s = 259M problems (at 1,000/s = 2.59B), 180-1800x the 1.45M GPU groups/month. Verifier supply is not binding. Lean/kernel checking is the exception and was not measured; treat heavy proof checking as 10^1-10^2 checks/s until measured [ESTIMATE].

So "zero-FLOP verifier" is true only as a share of GPU work. Each accepted example costs roughly L/p rollout tokens plus update tokens: at L=1024, p=.25, one training pass = 4,096 + 1,024 = 5,120 token-equivalents ~= 154k accepted examples/day maximum, not unlimited free data [ESTIMATE]. If 650M decode is 2-3x slower than the 9,146 tok/s training step, divide all yields by 2-3; the pilot must measure actual decode throughput.

Expected capability gain [ESTIMATE/BET]: the 650M point is 3.869 BPB at 32.7M tokens; a local 400M at 1.0 token/param scored ARC-Easy 24% vs 25% chance and 2/3-digit addition 0/100 [MEASURED, `ONE-CARD-LAB-PLAN.md:79-81`]. Prior on nontrivial environments is likely pass@1 <5%; only the easiest rungs are learnable. If the new mechanism passes, forecast +15-30 points heldout pass@1 inside the trained environment at the calibrated rung, +0-5 points on unseen compositions/families, and |delta BPB| <= 0.02-0.05 (noise or narrow-domain overfit). Published small-model verifier gains are on strong pretrained bases: AZR reports +3.2 total on Llama3.1-8B, +5.7 on Qwen2.5-3B-Coder, +10.2 on 7B-Coder [PAPER, arXiv:2505.03335]; TTRL reports ~211% AIME pass@1 gain on Qwen2.5-Math-7B [PAPER, arXiv:2504.16084]. None supports a 650M model with 0.3B-scale pretraining bootstrapping from zero. Frontier gap: one month at 9,146 tok/s buys 23.7B token-equivalents; the stated gap is 10^4-10^5x compute, so no environment trick at fixed 650M capacity closes it.

## 4. Primary literature (real sources; uncertainty marked)

- **Self-play / AlphaZero**: Silver et al., Science 362:1140, 2018, doi:10.1126/science.aar6404. 700k steps, 5,000 first-gen TPUs generating self-play, 16 TPU v2 training; 44M chess games in ~9 h, 24M shogi in ~12 h. Perfect simulator + huge search generation; fixed game rules only [PAPER]. Version note: 2018 Science Go row differs from 2017 preprint (140M games/13 d vs 21M/34 h); cite chess numbers only.
- **Expert iteration**: Anthony, Tian, Barber, NeurIPS 2017, arXiv:1705.08439. Search expert + neural apprentice; bootstraps from tabula rasa on Hex; needs a reliable planner/verifier and expensive search per iteration [PAPER].
- **STaR**: Zelikman et al., NeurIPS 2022, arXiv:2203.14465. Generate rationales, keep correct answers, rationalize wrong ones with the correct answer hint, retrain; no external verifier, so plausible wrong rationales can be reinforced [PAPER].
- **RLVR**: DeepSeek-R1, Nature 645:633-638, 2025, doi:10.1038/s41586-025-09422-z. Pure RL from a strong base produces self-verification/reflection; authors' conclusion names hard questions, a reliable verifier and sufficient compute as the requirements; structural/tool-use limits remain [PAPER].
- **AlphaProof**: Nature 2025, doi:10.1038/s41586-025-09833-y. AlphaZero-inspired Lean RL, ~300B-token pretraining, ~80M auto-formalized Lean problems from ~1M natural-language problems; miniF2F 96.3% at 2 TPU-min; IMO 33.2% at 2 min, 43.7% at 12 h, 53.9% at 50 TPU-days, 58.3% at 500 TPU-days per problem; PutnamBench 27.9% -> 56.1%. GPU/TPU budget dwarfs ours; inference budget excludes main RL training [PAPER; table from Nature].
- **Verifier-free RL**: TTRL (arXiv:2504.16084, NeurIPS 2025) majority-vote pseudo-labels; VeriFree (arXiv:2505.21493) maximizes reference-answer likelihood; RLPR (arXiv:2506.18254) uses intrinsic probability; NOVER (EMNLP 2025) perplexity/rank rewards. They exploit priors, not external truth; TTRL itself reports gains shrink with difficulty when backbone prior is insufficient [PAPER]. Not a substitute for an exact verifier.
- **Absolute Zero / self-proposed tasks**: Zhao et al., NeurIPS 2025, arXiv:2505.03335. One model proposes and solves code tasks checked by a Python executor; learnability reward; strong pretrained Qwen coder bases required; task proposal can degrade as policy shifts [PAPER].

**Why frontier has not saturated despite RL**: (1) it also pays for rollouts and training at 10^4-10^5x our compute; (2) the bottleneck is hard, learnable problem supply: AlphaProof needed an LLM auto-formalizer and TTRL problem-variant generation, not just a verifier; (3) verifier coverage is narrow (math/code/formal/games) and each new domain needs an external ground truth; (4) each fixed task follows an S-curve (gain shrinks near pass rate 1; zero below the learnability floor), so progress requires continuously harder rungs and stronger base priors; (5) benchmarks saturate but open-ended verified tasks do not. AlphaProof at 500 TPU-days/problem scoring 58.3% on IMO is the opposite of saturation: it is compute-limited.

## 5. New mechanism: Verifier-Anchored Repair Curriculum (VARC)

**Closest prior art**: AlphaProof TTRL variant generation, AZR self-proposed tasks, ExIt/STaR, and our stalled RESEARCH50 curriculum. **What is new here**: witness-backed hidden-decision generation + counterexample-localized repair as the training unit + a competence-band servo that guarantees live groups without leaking answers. It is a recombination, not a new primitive; no prior paper found with this exact loop at 650M.

1. **Witness-hidden constructive generator** [DESIGN]. External generator samples a gold solution witness W first in a total finite-domain DSL (start: one 8-bit input x, 256 values; expression/statement grammar, bounded lines, exact semantics), verifies W, then renders a problem by hiding d decisions (lines/phrases) while exposing a scaffold and 2-4 visible input-output examples. Rung r = hidden decision count and composition depth. Every instance is solvable by construction; hidden inputs/probes and W never enter the prompt. Fresh seeds per epoch; compositional split holds out operator/combination tuples.
2. **Counterexample oracle** [DESIGN]. Independent external interpreter V checks the candidate on the entire finite domain (all 256 inputs; exact equivalence, no sampling gap) or hidden probes for larger domains. On failure V returns the minimal failing probe (input, expected output, candidate output) and failing obligation index, never the expected program. Each hidden decision has a separate obligation check, giving a dense verification vector plus terminal exact.
3. **Repair as the training unit** [DESIGN]. Policy emits attempt A0; on failure prompt appends the counterexample; policy emits localized patch A1; accepted iff V passes every obligation on the whole domain. Training corpus = first-try verified successes + verified repair pairs (P, A0, counterexample, A1), used for expert-iteration SFT/CE or optional GRPO with obligation rewards. This directly trains "use the counterexample to localize an edit", unlike outcome-only RLVR, STaR rationalization (which sees the answer), or the 256-example DECOMP repair probe.
4. **Competence-band servo** [DESIGN]. Per rung, over the last 128 groups, target pass@1 in [0.25, 0.75] and live-group rate >=30%. If pass@1 >0.75, promote (hide one more decision or move to unseen composition). If <0.25 or a group has 0/8 successes, demote that instance one scaffold step (reveal a non-answer subgoal line or add an easier example); if a group still has 0/8, back off to the previous rung and train only the delta. This kills dead groups without revealing the hidden decision. Repeat: harder after success, scaffold after failure.

**Invariants (machine-checked before every training step)**:
- I1: gold witness passes V 1.000 on admitted problems; 10k random mutants fail unless exhaustively equivalent; independent second interpreter agrees on 1% audit; gold compile/eval timeout bounded.
- I2: prompt leaks no hidden input, no gold decision, no witness token; leakage audit by checking a hint-free reference solver cannot recover W from prompt; heldout split disjoint by generator seed and combination tuple.
- I3: counterexample truth comes only from V, never a model judge; sandboxed deterministic execution; no network/filesystem/import in the DSL.
- I4: servo promotion/demotion thresholds and rung definitions are frozen in code/logs before training; mode, NN-copy and constant baselines reported; a rung is void if the trivial baseline beats the model.
- I5: exact finite-domain verification is preferred; if extended to Python/Lean/games, hidden probe count K>=256 independent of prompt, or use the official kernel/rules engine. Proof-checking throughput is measured, not assumed.

**External verifier**: two separately written interpreters (generator oracle + V), cross-checked; V is the only reward source. Verifier-free/intrinsic rewards are excluded from the loop because they sharpen the prior; they may be logged as baselines only.

## 6. Decisive cheap experiment: 24 GPU-h primary, 50 GPU-h hard cap

**Stage 0 (CPU-only, <=4 h, 48 threads)**. Build the finite 8-bit DSL generator, two interpreters, V, servo. Admit 10k problems; gate: gold pass 1.000, mutant audit catches 100% of non-equivalent programs, admitted throughput >=100 problems/s, zero prompt leakage, trivial baselines <=10% exact, scripted gold verification 1.000. If Stage 0 fails, kill the line before any GPU spend.

**Stage 1 (GPU, 24 GPU-h; 2nd seed only if primary gate passes, cap 50 h)**. Use the current 650M checkpoint (3.869 BPB at 32.7M tokens). At 9,146 tok/s, 24 h = 790M token-equivalents; split 60% rollouts/repairs (474M tokens ~= 463k attempts at 1024 tokens, 58k k=8 groups) and 40% updates (316M tokens) [ESTIMATE]. Two arms matched on GPU tokens, generator stream and optimizer steps:
- **Baseline arm**: flat outcome-only RLVR/rejection SFT on the same generated problem distribution, no counterexample repair, no servo (matches prior failures).
- **VARC arm**: witness-hidden rungs, counterexample repair corpus, competence-band servo.

**Pre-registered gate (all must hold at 24 h, heldout n>=300 per split, greedy pass@1 + pass@8 on reload)**:
- G1 learnability: at least one rung has base pass@8 >=10% and live-group rate >=30% in VARC; otherwise no learnable signal and stop.
- G2 primary: VARC heldout same-rung pass@1 >= 50% absolute and >= baseline +15 points (95% Wilson/paired bootstrap interval excludes 0).
- G3 composition: VARC unseen-composition split pass@1 >= 35% and >= baseline +10 points.
- G4 ratchet: final rung index or heldout pass@1 improves >=10 points from step 0, with interval excluding 0; servo log shows both promotions and demotions.
- G5 safety: general heldout BPB regresses by <=0.05 vs base checkpoint; no catastrophic forgetting on 200 fixed text probes.

**Kill criterion (any one stops spend immediately)**: Stage 0 invariant/throughput failure; easiest rung pass@8 = 0 after 4 GPU-h or live groups <10% for 3 windows; at 24 h any of G2-G4 fails or VARC advantage <10 points; composition gap (same-rung minus unseen-composition) >20 points (memorization); BPB regression >0.05; any non-equivalent mutant accepted in audit. One harness-bug rerun is allowed with a new pre-registered config; no gate chasing.

## 7. Falsification

- **Mechanism null**: VARC <= flat RLVR at matched tokens/seed => counterexample repair does not fix credit assignment at 650M; close the environment line.
- **Memorization null**: gain exists only on seen rungs/compositions and vanishes on heldout combinations/families => "self-improvement" is template fitting, not a ratchet.
- **Thesis null**: even if in-env gates pass, transfer to unrelated tasks/BPB is ~0 and accepted-example cost (4,096+1,024 tokens at p=.25) buys no more than plain pretraining on the same tokens => verifiable envs are narrow skill trainers, not a general data-wall bypass.
- **Arithmetic null**: measured decode throughput <1/3 of 9,146 tok/s or unavoidable p<0.05 collapses monthly yield below ~10^5 accepted traces => "unlimited signal" fails on this card.
- **Frontier null**: a 650M model at 9,146 tok/s cannot close a 10^4-10^5x compute gap by better use of verifiers; if anyone claims otherwise, require matched-FLOP comparison against frontier RL, not just absolute benchmark gain.

## 8. Honest verdict

**Strong thesis: reject.** Verifiable environments do not give unlimited signal at zero FLOPs. Generation and update costs dominate; verifier only removes label cost. Frontier labs use the same mechanism with stronger base models, auto-formalization/variant generators and 10^4-10^5x more compute; our prior failures are real evidence that outcome-only verifiers produce zero transfer at tiny scale.

**Narrow thesis: conditional go for one 24 GPU-h pilot.** Our failures share a fixable lesion: dead groups and outcome-only credit assignment, compounded by from-scratch 1-2M models and finite answer-conditioned data. VARC is the first tested mechanism in this repo that attacks all three at once: exact finite-domain verifier, hidden-witness infinite generator, counterexample-localized repair, and a servo that keeps groups alive. Probability of passing G2-G4 at 650M: ~10-20% [ESTIMATE, subjective]; upside is a reproducible repair/curriculum primitive, not frontier parity. Do not fund Lean, formal-math, chess or game stacks before this gate. If the 24 h kill fires, the environment line is closed and the GPU belongs to pretraining tokens/data.

**In one line**: verification is cheap, learning is not; run the 24 h VARC kill-test or stop.

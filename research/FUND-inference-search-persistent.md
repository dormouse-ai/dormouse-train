# FUND: inference-time search and persistent loops for a 650M model

Wave F03, 2026-12-18. Read-only, no GPU, no git. Tags: **MEASURED** = local repo number; **(brief)** = from task
brief, not relocated locally; **ESTIMATE** = arithmetic from measured constants; **PAPER** = published claim;
**DESIGN** = proposed or unmeasured projection.

## 1. Thesis

Inference-time compute is the cheapest remaining lever, not because it is proven but because it is the only
one that needs zero pretraining and stops on an exact external verifier. A 650M proposer plus a checker plus
a persistent search policy can buy coverage on tasks whose success is machine-decidable (unit tests, exact
answers, game rules, formal checkers) at a cost of seconds-to-hours on one 16 GB card. It cannot buy
knowledge or valid-call competence: our measured agentic pass@1 is 34% (brief) or 6% local pre-fix3, with
pass@8-pass@1 gap 0 (brief/MEASURED), pass@64 = 8.3% on the old checkpoint (MEASURED), 7 of 8 task families
at 0/43 (MEASURED), and Terminal-Bench 4.1 at 0/21 real (MEASURED). Naive best-of-N already fails here:
64 samples behave like 5.6 independent draws because the policy repeats one failure (MEASURED, PASSK-REFUTED).
So the design must attack diversity and failure-mode repetition, use only exact checkers for acceptance, and
be gated by one cheap experiment before any large spend. If that gate fails, the gap to frontier capability
is a capability/coverage wall, not a test-time-compute wall.

## 2. Arithmetic

### 2.1 Generation throughput and token budget

Card: RTX 5070 Ti 16 GB, fp4 peak 483 TF, bf16 dense 90.5 TF, 729 GB/s. Model 649.6M, 0.895 s/step @8192 tok
= 9146 tok/s training, peak 10.067 GiB, nominal 6N = 3.90 GFLOP/tok (all MEASURED(brief) / MEASURED).

| quantity | value | tag |
|---|---:|---|
| training step throughput (fwd+bwd+opt, 8192 tok) | 9,146 tok/s = **790M tok/day** | MEASURED |
| forward FLOPs (matmul, T=8192 ledger) | 1.373 GFLOP/tok (2N = 1.30) | MEASURED ledger |
| peak-rate forward floor (fp4 part 1.24 GFLOP/tok @483 TF + bf16 ~0.9 @90.5 TF) | ~12.5 us/tok = ~80k tok/s, unattainable | ESTIMATE |
| batch-1 decode (memory-bound weights ~0.4 GB at 729 GB/s; lowbit kernel eff 10-25%) | 180-450 tok/s; prior 400M graph measured 241.8 tok/s | ESTIMATE / MEASURED |
| batched continuous decode, B=32-64, short samples (1-4k tok) | 5-20k tok/s effective incl. prefill; use **10k tok/s** anchor | DESIGN |
| tokens/day at 10k / 20k tok/s | 864M / 1.73B | ESTIMATE |
| 10^8 tokens | 2.8 h at 10k tok/s | ESTIMATE |
| 10^9 tokens | 27.8 h = 1.16 days at 10k tok/s | ESTIMATE |
| 10^10 tokens | 11.6 days at 10k tok/s = 5.8 days at 20k | ESTIMATE |

Correction to the framing: 10^10 generated tokens/day per problem is not reachable on one card
(needs 116k tok/s, above the bf16 forward floor ~100k tok/s and 10x measured-anchored rate). The honest
per-day budget is **0.4-1.7B generated tokens/day** (50% duty for tool/prefill), i.e. 10^8-10^9 per problem
per day, 10^10 over 6-12 days. KV memory is not the limiter: GQA KV 2,560 B/tok (5 layers, 2 kv heads,
64 dim), 64 seq x 2k tok = 320 MiB, KDA state 3.125 MiB/session, weights <1.3 GiB, all fit 16 GB (DESIGN
arithmetic).

### 2.2 Search budget per task

Candidate = 1 episode, EST 1,500 generated tokens (12 steps; tweak per family). At 10k tok/s that is
6.7 candidates/s = 24k/h = **0.58M candidates/day**; at 2k effective, 115k/day. Per-problem budgets:
64 candidates = 96k tok = 10 s at 10k tok/s (~1 min at 2k); 1,024 candidates = 1.54M tok = 2.6 min
(~13 min); 72k candidates (the extrapolated fit's 78.5% point) = 108M tok = 3 h (~1 day at 2k).
Budget does not block N=10^3-10^5; proposer diversity and verifier coverage do.

### 2.3 Expected pass@k from measured pass@1/pass@8 data

Measured on old 193-400M policy, 288 exact-checker tasks: pass@1 = pass@8 = 6.0% (3/50), pass@64 = 8.3%
(24/288); 8 draws act like 4.1 independent, 64 like 5.6; fitted curve pass@N = 8.3% x (N/64)^0.32
(MEASURED, PASSK-REFUTED, BEST-OF-N-CEILING). iid formula 1-(1-p)^N would give 39% at N=8 and 98% at N=64
for p=6%, falsified by the measurement. Current 650M/brief checkpoint: pass@1 = 34%, pass@8 = 34% (gap 0).

| N candidates | iid p=6% | measured/fit (old ckpt) | tag |
|---:|---:|---:|---|
| 1 | 6.0% | 6.0% | MEASURED |
| 8 | 39% | 6.0% | MEASURED |
| 64 | 98% | 8.3% | MEASURED |
| 256 | ~100% | 12.9% | fit |
| 1,024 | ~100% | 20.2% | fit / projection |
| 4,096 | ~100% | 31.4% | fit / projection |
| 18,600 | ~100% | 51.0% | fit extrapolation, not a forecast |
| 72,000 | ~100% | 78.6% | fit extrapolation, not a forecast |

Trap: the fit says 51% and 78.5% are hours away, but it was fitted on a distribution where only 1/8
families had any success and 44% of episodes emitted no valid call. Extrapolating a power law past the
support is how inference-search claims become fake. Unlock condition: make draws closer to independent,
then re-fit on heldout; until then expect 8-20% at N=64-1024 on solvable families and ~0 elsewhere.
Also, exact-checker best-of-N equals pass@N (no ranking required, accept first exit 0); an imperfect learned
judge is only safe as a pruner, never as the accepter (PAPER: verifier false-positive tail caps BoN,
arXiv:2507.12399, 2610.19362 in local notes).

### 2.4 What verifier/critic training costs

Exact checkers for the 288 tasks and code tests cost 0 GPU-h (already exist). A learned PRM/critic, only
worth trying after diversity gate: 10k prompts x 16 rollouts x 1.5k tok = 240M tok generation = 6.7 h at
10k tok/s; train a 100M-650M critic on 240M tok at ~9k tok/s = 0.7-7.4 h/epoch, 2 epochs, total
**~10-25 GPU-h** plus ~30-100% scoring overhead at inference (DESIGN/ESTIMATE). It cannot repair pass@8
gap 0 because ranking flat candidates adds nothing; skip until pass@k gap >= 10 pts (aligns with RL-1 gate).

### 2.5 "24h persistent" reality versus Astra

Astra (brief): 78.5% on hard math research problems in 24h persistent mode, ARC-AGI-3 Max 98.5%, TB 4.1
51.0% at $13.83/task, AA Index 64. Our 24h per problem buys 0.4-1.7B generated tokens, ~10^5-10^6
candidates, no new weights. That is real compute, but it is spent against a proposer whose eval BPB is
3.869 at 32.7M tokens, real TB 4.1 is 0/21, and no math/research benchmark exists (MEASURED). Hard research
math has no cheap exact verifier; the Astra number also includes frontier-scale pretraining and tooling
that 10^9 search tokens cannot substitute. On narrow verifiable families 24h persistent is worth testing;
on research math and ARC-AGI-3 it is a lottery with no measured ticket.

## 3. Primary literature (real; uncertain items marked)

- Snell et al. 2024, arXiv:2408.03314: compute-optimal test-time scaling, adaptive allocation beats uniform BoN >4x (PAPER).
- Brown et al. 2024, arXiv:2407.21787: repeated sampling raises pass@k coverage; coverage needs a verifier (PAPER).
- Wang et al. 2022, arXiv:2203.11171: self-consistency majority vote helps large CoT models (PAPER); local <=1B is negative (MEASURED).
- Lightman et al. 2023, arXiv:2305.20050: process supervision beats outcome supervision for reward models (PAPER).
- Wang et al. 2023, arXiv:2312.08935 (Math-Shepherd): PRM without human step labels via completion estimation (PAPER).
- Guan et al. 2025, arXiv:2501.04519 (rStar-Math): 1.5B-7B policy + self-evolved PRM + MCTS reaches strong math (PAPER, not reproduced).
- Muennighoff et al. 2025, arXiv:2501.19393 (s1): budget forcing + 1k curated long-CoT traces scale test-time compute (PAPER).
- Romera-Paredes et al. 2024, Nature 625:468-475 (FunSearch): LLM proposer + exact evaluator + evolutionary archive (PAPER).
- Davies et al. 2025, arXiv:2506.13131 (AlphaEvolve): evolutionary coding agent with automated evaluators (PAPER).
- Li et al. 2022, arXiv:2203.07814 (AlphaCode): massive sampling + test-based filtering reaches competitive coding (PAPER).
- Wu et al. 2024, arXiv:2408.00724: inference scaling laws, smaller model + more inference trades against larger model (PAPER).
- Huang et al. 2023, arXiv:2310.01798: LLM self-refine degrades without external feedback (PAPER).
- Gao et al. 2022, arXiv:2210.10760: reward-model overoptimization scaling (PAPER) motivates exact acceptance.
- arXiv:2507.12399 (ROC-n-reroll) and arXiv:2610.19362 (tail competition): imperfect verifier caps BoN (PAPER, 2026 IDs local notes).
- arXiv:2611.11201: self-consistency loss <=1B (PAPER, local note, not independently re-verified).

## 4. New mechanism: Verifier-gated Taboo Restart Search (VTRS)

DESIGN. A System 2 wrapper, not a model change. One persistent controller runs a pool of fresh-context
episodes against an external exact verifier, and spends compute only on families that emit valid actions.

Loop:
1. Proposer (650M) emits one candidate in a clean context, temperature > 0, prompt template drawn from a
   bandit over templates/strategy hints.
2. Runner executes candidate in a sandbox, runs the exact checker (exit code, hidden unit test, exact
   answer match, game rules). Accepted iff external verifier passes and re-verifies deterministically.
3. On failure, compute failure signature = hash(family, exit code, first failing test id, normalized error
   line). Append to a taboo set for this task; next candidate must use a different template or strategy.
4. If K consecutive candidates share one signature, ban that template/strategy arm and force structural
   mutation (different algorithm skeleton, different tool call ordering, different decomposition), not
   just higher temperature. This targets the measured "64 attempts repeat the same error".
5. Multi-armed bandit over families/templates with early stop on success; archive stores verified
   trajectories and failure-signature frequencies, never full failed traces in the context.
6. Persistent mode: checkpoint controller state (taboo set, bandit counts, archive hashes) so a 24h run is
   resumable; no context accumulation across candidates.

Invariants (each checkable, fail = red):
- I1 Acceptance only by exact external verifier; model self-report DONE, majority vote, and learned judge
  score never accept. Re-verify accepted artifact from clean state before counting.
- I2 Verifier is read-only and hashed; candidate cannot modify test/checker files; hidden heldout tests
  are not shown to proposer.
- I3 Consecutive rejects in one lineage must change failure signature; K=3 duplicate signatures bans that
  arm. Log unique signatures per 64 candidates (diversity counter) and valid-call rate.
- I4 Fresh context per candidate; prompt includes only task + compact failure summary (signature strings,
  no trace replay), preventing self-refine contamination.
- I5 No credit across budget: each accepted solution records tokens generated, candidates spent, wall
  time; early stop default. Failed run is reported failed.
- I6 Every run emits counters (candidates, valid calls, unique signatures, checker passes, tokens); any
  counter = 0 on an enabled mechanism blocks the run (same convention as Counter checks in this repo).

External verifier: exact task checker plus hidden tests, no LLM judge; makes BoN honest (exact-checker BoN = pass@N).

## 5. Decisive cheap experiment on our card (<=50 GPU-h, target ~15 GPU-h)

E1: paired A/B on existing 288-task exact-checker suite, heldout 50 tasks disjoint from train, same
checkpoint, same token budget (re-measure baseline first: 6% vs 34% conflict must be resolved on the
live checkpoint, per-family pass@1/8/64).
- Arm A (control): plain independent sampling, T=0.8, fresh context, standard prompt, accept first
  checker exit 0, N=64 and N=128.
- Arm B (VTRS): same sampler and budget + failure-signature taboo + template bandit + structural mutation
  at K=3 + early stop.
- Sample: 50 heldout tasks x 64 candidates x 2 arms = 6,400 episodes; at 1.5k gen tok/episode = 9.6M
  tokens; at 10k tok/s = 16 min pure, with batching/prefill/tool overhead budget 8-15 GPU-h. Add 2 CPU-h
  for checker harness, signature extraction, atomic logging. No critic training, no pretraining, no git.
- Primary gate (pre-registered): PASS iff Arm B beats Arm A on search pass@64 by >= +10 pts absolute AND
  unique failure signatures per 64 candidates at least 2x Arm A AND at least 2 previously zero families
  become non-zero. Secondary: tokens per solved task, valid-call rate, per-family table.
- Kill criterion: if Arm B <= Arm A + 3 pts, or diversity counter does not increase, stop the search line:
  temperature/mutation does not create new coverage, the wall is proposer capacity/valid-call, not search
  compute. Spend switches to SFT/format data, not more inference. One retry only on a harness bug with
  new evidence; no repeated runs to fish for a pass.
- Instrumentation: checker exit status, valid-call flag, failure signature, template arm, tokens,
  candidate index; machine-checkable summary JSON with all counts.

## 6. Falsification

- No pass@k lift at fixed tokens when diversity is forced: test-time compute cannot manufacture coverage
  the 650M proposer never emits; "System 2" is dead at this scale.
- Lift appears only on synthetic checker family (e.g. sort) and not on heldout real tasks: gain is
  benchmark-shaped, not capability.
- Unique signatures rise but checker passes do not: failures are diverse but all wrong, verifier-limited
  or capacity-limited; search cannot close it.
- Learned PRM/critic cannot beat exact checker or random on heldout: critic training is not worth 10-25
  GPU-h; majority/self-consistency already measured worse at <=1B; do not revive it.
- Batched throughput <2k tok/s: day budget drops below 2e8 tokens; long persistent agent loops lose to
  short exact-verified bursts; revise the 24h claim down.
- Best-of-N with exact checker saturates <20% on heldout despite >=10^8 tokens/problem: gap to frontier
  is not closable by inference at 650M; need pretraining/SFT scale, not search.

## 7. Honest verdict

Inference-time search is worth exactly one cheap test and no more until its gate passes. On local measured
data the evidence is currently negative: pass@8 = pass@1, pass@64 = 8.3%, 7/8 families zero, TB 4.1 0/21,
majority vote worse than greedy, MTP speculation closed, 44% episodes emit no valid call. But the mechanism
is cheap (one 650M proposer, exact free checker, 10^8-10^9 tokens/day, ~15 GPU-h test), and all negative
evidence shares one confound: sampling never produced independent candidates. VTRS tests that confound
directly. Realistic payoff if PASS: coverage on exact-verifiable heldout families rises from 6-8% to 20-40% at N=64-1024, a real but narrow win; frontier targets (TB 4.1 51%, 24h research math
78.5%, ARC-AGI-3 98.5%) remain out of reach at 650M because they need proposer knowledge and valid-call
competence first. Best case is a cheap, honest System 2 for verifiable tasks; worst case is a 15 GPU-h
refutation that points the budget at SFT/data instead. Do E1 before building anything persistent.

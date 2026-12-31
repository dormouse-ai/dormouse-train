# RESEARCH50: Sudoku constraint-propagation revival

Status: design only. No run yet. Source failure: `SUDOKU.md` (train/research/SUDOKU.md:1-17),
code `tools/sudoku_proto.py`. This doc pre-registers cause, training, experiment, and kill gates.

## 1. What failed, in numbers

- Budget: 120 steps x bs32 = 3840 examples/arm, 0.53 epoch. Final loss plain 1.36, loop 1.1-2.2
  noisy by sampled P. Loop wall 1389 s under host contention (load avg ~62).
- Outcome: exact 0/800 both arms. Cell accuracy plain 0.660, loop 0.481. Loop below plain at
  every tier, violations higher. Singles baseline on same test: T1 1.000, T2 0.930, T3 0.625,
  T4 0.500 (SUDOKU.md:5).
- Pass curve: exact P1=P2=P4=P8=P16=P32=0.000, cell flat 0.4809 at every pass (SUDOKU.md:13).
- Commit activity at P1: fraction of blanks with conf >= 0.85 is 0.000 (SUDOKU.md:13).
- Forced commit-all-argmax diagnostic: cell P1 0.4803 -> P8 0.4801 (SUDOKU.md:13). So the flat
  curve is not only the threshold. The model does not improve its own filled grid either.

## 2. Diagnosis: three independent breaks, each sufficient

Break 1, deadlocked gate. Inference commits only cells with softmax >= 0.85
(`sudoku_proto.py:549-552`). Measured coverage at P1 is 0.000. Zero commits means
state_{t+1} = state_t_input exactly, and a deterministic model returns identical logits
every pass. Flat curve is then guaranteed by construction, before any question about
learned propagation. Tau 0.85 was chosen without calibration, and an undertrained model
is underconfident.

Break 2, oracle states in training, own states at test. Training commits a cell only when
argmax equals the solution, detached (`sudoku_proto.py:501-502`). Later passes therefore
see givens plus a subset of correct cells. Inference sees givens plus the model's own
confident cells. The model never trains on states it creates, never sees its own errors as
input, and never learns recovery. This is the train/test input mismatch named by scheduled
sampling (Bengio et al., NeurIPS 2015, arXiv:1506.03099): training on ground-truth previous
tokens, inference on own tokens, errors compound in unseen states.

Break 3, solution-only supervision rewards a 1-pass shortcut. Every pass is trained with CE
against the final solution on all originally blank cells (`sudoku_proto.py:497`). Nothing
labels which cells become forced only after other cells fill. The loss-minimizing strategy
is single-pass pattern completion from the initial puzzle, and iteration adds nothing.
Depth sampling worsens it: 85% Geometric(0.5), mean P=2 (`sudoku_proto.py:492`), so most
steps train P=1-2 while test runs to P=32.

Confound that stays open: scale. 120 steps at 0.53 epoch is too little to separate
"training design wrong" from "training too short". Any revival must give every arm the
same larger budget and must check engagement at early checkpoints, not at the end.

Semantic mismatch found during this design (measured, test set, n=200/tier, synchronous
singles rounds computed from puzzle only):

| tier | solved | sync rounds med / p90 / max | new cells per round med |
|---|---|---|---|
| T1 | 1.000 | 3 / 5 / 7 | 11 |
| T2 | 0.930 | 5 / 9 / 13 | 7 |
| T3 | 0.625 | 8 / 12 / 18 | 5 |
| T4 | 0.500 | 9 / 14 / 19 | 4 |

The existing `singles_solve` sweeps are asynchronous (assign immediately inside the scan,
`sudoku_proto.py:233-245`): T1 solves in median 1 sweep with ~37 cells. A loop pass is a
synchronous update: the model sees one state and emits all cells at once. Trace supervision
must therefore use synchronous rounds (collect all cells forced from the round-start
snapshot, naked singles plus hidden singles, apply at once). Depth needed is 3-7 rounds for
T1, 5-13 for T2, not the geometric-mean-2 distribution used before.

## 3. What the primaries establish, and their limits

- Palm, Paquet, Winther (NeurIPS 2018, arXiv:1711.08028), Recurrent Relational Networks.
  Graph recurrence over cells, relational reasoning "upwards of 64 steps", 96.6% on the
  hardest Sudoku set. Lesson: many-step cell-to-cell iteration can learn Sudoku when the
  architecture passes messages between the right cells. Limit: explicit peer graph; our
  transformer must learn peer attention from position embeddings alone.
- Yang et al. (ICLR 2024, arXiv:2311.12424), Looped Transformers are Better at Learning
  Learning Algorithms. Looped transformer matches standard transformer on in-context
  data-fitting problems with under 10% of the parameters; looping emulates iterative
  algorithms. Lesson: shared-weight iteration plus matching training methodology, not
  looping alone. Limit: continuous fitting algorithms, no discrete commit step.
- Wang et al. (2025, arXiv:2506.21734), Hierarchical Reasoning Model. 27M params, 1000
  training examples, Sudoku-Extreme 55.0% test accuracy, no CoT and no intermediate
  supervision: deep supervision means repeated final-answer loss over segments with
  detached latent carry-over. Lesson: latent recurrence with per-segment answer loss works
  at large compute per example. Limit: it explicitly does not supervise intermediate
  states. Our explicit grid scratchpad is the opposite choice, so intermediate-grid
  supervision is the analog of their segment loss for us, not a copy of their method.
- Jolicoeur-Martineau (2025, arXiv:2510.04871), Tiny Recursive Model. One 2-layer network,
  7M params, latent recursion n times then one answer update, repeated for N_sup=16
  improvement steps with loss at every step; the model improves its own current answer y.
  Lesson: supervise every improvement step, on the model's own evolving answer. Limit:
  latent state, Sudoku table values not extracted here, no claim used from it.
- Bengio et al. (NeurIPS 2015, arXiv:1506.03099), Scheduled Sampling. Anneal from true
  previous token to own generated token during training. Directly prescribes annealing
  oracle commits to own commits (Break 2 fix).
- Chang et al. (CVPR 2022, arXiv:2202.04200), MaskGIT. Iterative parallel decoding that
  commits a confident subset of masked positions per step and re-predicts the rest.
  Supports confidence-ordered partial commitment as the decoding pattern, with the commit
  schedule trained and tested identically. We take only the pattern, no numbers.

Synthesis: iteration engages only if (a) intermediate states are the model's own,
(b) every step has a local learnable target, (c) training covers the depths used at test,
(d) the commit gate has nonzero coverage at controlled precision. The failed run broke
all four. HRM/TRM show a latent-state route exists; this proposal tests the explicit
propagation route. If the one-step operator gate fails (G0 below), pivot to an
HRM/TRM-style latent replication as a separate proposal. Do not scale Sudoku training
blindly.

## 4. Proposed training: trace loop v2

Reuse LoopModel unchanged (2.135M params, d256, 4 blocks, `sudoku_proto.py:422-431`) for
the decisive run. Only training changes, so any gain is attributable to training.

Data. Precompute a synchronous trace per puzzle: S0 = puzzle, S_{k+1} = S_k plus all cells
forced by naked or hidden singles in S_k, until solved or stalled. Store grids S_k,
new-cell masks N_k, candidate masks M_k (81x9 bool: digits not present in filled peers).
T3/T4 stall states are kept: abstaining on unforced cells is part of the target.
Apply existing `augment_batch` transforms (band/stack perms, transpose, digit perm) to all
S_k of a puzzle consistently. Storage: padded uint8 array, N=7200, Rmax about 20, about 12 MB.

Per-pass loss, given current state S (may be an own-rollout state):
- Relabel from S itself, not from the oracle trace: compute candidate masks of S, find
  cells forced by singles in S, keep those whose digit equals the solution. Call this set
  N(S). If S contains wrong commits, they shrink candidate sets; forced-and-correct cells
  remain well-defined as long as every committed cell is either given or checked against
  the solution. Ambiguous forced cells (forced in S but digit differs from solution) are
  excluded from N(S) and counted as dead-state events (diagnostic).
- CE on N(S) cells, weight 1.0. CE on already filled correct cells, weight 0.1 (retention).
- CE on not-yet-forced blanks: weight 0.0. This is the key change. Supervising them to
  the solution is Break 3.
- Optional mask arm only: BCE on candidate masks from a shared 256->9 head (+2.3K params),
  weight 0.3. Kept out of the decisive run; see Section 5.

Rollout inside training (must equal inference):
- Start state: sample a trace state S_t, t uniform over the trace. Early curriculum
  weights late t (short remaining chain); C1 onward uniform t including S0.
- Roll forward with the model's own commits, detached between passes (as before), targets
  relabeled per pass from the current own state. P = remaining rounds from S_t (capped 24),
  not geometric. Loss averaged over passes with equal pass weight, so late passes with few
  new cells still count.
- Scheduled mixing for the oracle/own factor is an experiment arm (Section 5), not a
  default: own-commit probability anneals 0 -> 1 only in arms that need it.

Commit rule pi, identical in training and inference:
- Rank blanks by confidence (max softmax over digits 1-9). Commit cells with conf >= tau,
  at most K=16 per pass, highest confidence first. T1 rounds add median 11 cells, T2
  median 7, so K=16 rarely binds on correct behavior and caps error cascades.
- Conflict filter: do not commit a digit already present in a filled row/col/box peer.
  Cheap deterministic guard. Its effect is ablated later; report commits blocked by it.
- Stop when a pass commits nothing, or at pass 24 (T2 max 13 sync rounds, T4 max 19).
- Tau is calibrated, not guessed: after C0, pick tau* on held-out trace states as the
  largest coverage with committed precision >= 0.97. Freeze tau* for C1 onward and test.
  Starting value in C0: tau = 0.50. If no tau reaches precision >= 0.90 at coverage
  >= 0.10 per pass, stop at G0.

## 5. Curriculum tiers with exit gates

Gates are evaluated on held-out puzzles (existing test split, solution-disjoint). A tier
starts only if the previous gate passes. Budget per stage is wall-capped (Section 6).

C0, one-step operator. Starts: trace states from the last 2 rounds, plus synthetic
near-complete grids (blank 5-20 cells of a completed grid, all singles-forced). Horizon:
1-2 passes. Exit G0: teacher-state next-forced-cell argmax accuracy >= 0.90 on held-out
states; calibrated tau* exists (precision >= 0.97 at coverage >= 0.10/pass). Mask arm adds
candidate F1 >= 0.98. Fail G0 means the local elimination operator is not learned at this
size; stop, do not proceed to chains.

C1, full singles chain on T1. Starts at S0, free rollout to stall. Exit G1 (all):
diagnostics D1-D6 pass (Section 7); exact >= 0.70 on T1 test (singles baseline 1.000,
old loop 0.000).

C2, T2 chain. Same training, T2 starts. Exit G2: exact >= 0.70 on T2 (the old gate,
SUDOKU.md:14, retained now after C1), committed precision >= 0.95, closure coverage
>= 0.90 (D4).

C3, pairs extension (only after G2). New trace op: naked/hidden pair rounds remove
candidates without filling digits. Intermediate state = grid + candidate mask; mask
becomes a model input (deterministically recomputed after singles rounds). Claim scoped
separately: propagation beyond singles only if D3 holds for pair-eliminated cells.
T3/T4 are evaluated throughout for abstention quality (precision, coverage); exact is
not gated before C3 because singles-only caps T3 at 0.625 and T4 at 0.500.

Out of scope for v2: search/backtracking, revision of committed cells, candidate-mask
input. Each is a one-knob follow-up after a winner exists (Section 6). Wrong-commit
recovery is tested only if D6 fails while D1-D5 pass.

## 6. Decisive experiment: 2x2 factorial, pre-registered readings

Factors: supervision {solution CE (old), trace relabel (new)} x commit source in training
{oracle-filtered, own rollout}. Same model, params, steps, batch, lr, test set. Stage 1
runs C0 -> C1 on T1 only. Stage 2 scales the first arm passing G1 to C2, then C3.

| arm | supervision | training commits | role |
|---|---|---|---|
| A | solution | oracle | old loop, replication at new scale |
| B | solution | own | isolates exposure fix |
| C | trace | oracle | isolates supervision fix |
| D | trace | own | full proposal |
| E | plain 1-pass LM | n/a | matched reference (existing architecture) |

Pre-registered predictions, read from diagnostics in Section 7, not from final accuracy:
- Scale alone was the problem: A engages (D1, D5 pass) at stage-1 budget.
- Supervision is binding: C and D engage, A and B stay flat on D5 even if cell accuracy rises.
- Exposure is binding: B and D pass free-run gates; C passes D3 (teacher states) but fails
  D4 (free-run gap vs teacher-forced > 15 pts).
- None passes G0: peer attention at d256/4 blocks cannot learn the elimination operator.
  Pivot decision: latent-recursion replication (HRM/TRM pattern) or explicit peer-graph
  recurrence (Palm et al. pattern). Recorded as the outcome, not as failure to tune.

Budget rule (fixes the wall-truncation confound): measure seconds/step over the first 20
steps per arm, then set steps = wall_cap / sec_per_step, wall_cap pre-registered at 2 h/arm
for stage 1, checkpoints every 50 steps with D1-D3 evaluated at each checkpoint. Early-kill:
D1 fails at 2 consecutive checkpoints, stop the arm and log it. This replaces the old
pattern of discovering flatness after 1389 s. Arm E runs at the same wall cap.

Reserved one-knob ablations after a winner (not in stage 1): candidate-mask input arm,
conflict filter off, revision-capable commits, pairs module (C3).

## 7. Propagation-engagement diagnostics (gates at every checkpoint)

Final accuracy alone cannot show propagation. These can. Thresholds pre-registered for T1/T2.

- D1 Activity. Mean commits/pass over passes 2-4 > 0.5, and >= 80% of puzzles commit at
  least once by pass 3. Old run: coverage 0.000 at tau 0.85. Fail = deadlocked gate.
- D2 State motion. Committed-state Hamming change from pass 1 to pass 2 on >= 80% of
  puzzles. Snapshot-fill change reported separately; fill-only change does not count.
- D3 Operator, teacher states. On held-out trace states S_t: argmax accuracy on newly
  forced cells N(S_t) >= 0.90, and accuracy drop from round 0 to rounds >= 3 at most
  10 pts. Isolates the one-step operator from compounding errors.
- D4 Free-run closure. Committed-cell precision >= 0.95. Closure coverage =
  |committed cells in oracle singles closure| / |oracle singles closure| >= 0.90.
  Teacher-forced vs free-run exact gap <= 15 pts (larger gap = exposure problem, arm C signature).
- D5 Pass curve, the headline gate. Committed-cell accuracy strictly increases from P1 to
  P8, and exact-grid score non-decreasing within 1 pt. Flat curve fails regardless of level.
  Old run: cell 0.4809 at every P (SUDOKU.md:13).
- D6 Fixed-point audit. At stop (no commits), grid equals oracle singles closure on
  >= 90% of T1 puzzles. Trap test: feed the model's own P1 argmax-filled grid as state;
  pass 2 must either change >= 20% of wrong cells, or change ~nothing while committed
  precision stays >= 0.95 (clean abstention). Zero change with low precision is the old
  own-prediction fixed point, and fails.
- D7 Counterfactual peer sensitivity. Synthetic probes: take a state where one given is
  the sole eliminator of digit d for target cell x. Remove that given: prob of d at x
  should drop by >= 0.20 (median over probes). Restore it: prob recovers. Intervention,
  not correlation. Also report mean max-prob on not-yet-forced blanks (target: diffuse,
  informational only).
- D8 Mask arm only. Candidate-mask F1 >= 0.98 on teacher states. Elimination is a
  deterministic local operation; failure here means the representation is wrong.

Negative control: shuffled trace (next-state targets from a different puzzle) must collapse
D3 to near chance. If it does not, D3 is measuring leakage, fix the eval, not the model.

## 8. Risks and limits

- Wrong commits can empty a candidate set (contradiction). Relabeling from own state with
  solution check keeps targets defined; dead-state rate is logged per checkpoint. If it
  exceeds 20% of rollouts, precision gating (tau*) is too loose; recalibrate before scaling.
- Synchronous trace is defined from the puzzle state only; solution is used only to filter
  forced cells in corrupted own-states. No test leakage: test traces computed from test
  puzzles without solutions, same generator split as SUDOKU.md:5.
- Generalization claim is scoped: singles propagation on T1/T2, pairs only if C3 passes.
  Full-grid exact on T3/T4 needs search or learned guessing, which this design does not claim.
- If the goal becomes best Sudoku accuracy regardless of mechanism, HRM/TRM latent
  replication is the competing route (55.0% Sudoku-Extreme at 27M/1000 examples for HRM).
  This proposal exists to test the explicit-propagation hypothesis with falsifiable gates.

## 9. Implementation delta (prototype only, no src edits)

New code in a copy of `tools/sudoku_proto.py` (keep old file for arm A/E replication):
sync trace builder + candidate masks (~40 lines), relabel-from-state (~30), train-loop v2
with arm flags {supervision, commit_source, tau, K} (~80), diagnostics D1-D8 in eval
(~100). Data: `trace.npz` next to existing `data.npz`. Acceptance: stage-1 run produces,
per arm, checkpoint log with D1-D5 and wall time; G0/G1 verdicts recorded before any C2 spend.

## References

- Palm, Paquet, Winther. Recurrent Relational Networks. NeurIPS 2018. arXiv:1711.08028.
- Bengio, Vinyals, Jaitly, Shazeer. Scheduled Sampling for Sequence Prediction with
  Recurrent Neural Networks. NeurIPS 2015. arXiv:1506.03099.
- Yang, Lee, Nowak, Papailiopoulos. Looped Transformers are Better at Learning Learning
  Algorithms. ICLR 2024. arXiv:2311.12424.
- Chang et al. MaskGIT: Masked Generative Image Transformer. CVPR 2022. arXiv:2202.04200.
- Wang et al. Hierarchical Reasoning Model. 2025. arXiv:2506.21734.
- Jolicoeur-Martineau. Less is More: Recursive Reasoning with Tiny Networks. 2025.
  arXiv:2510.04871.
- Local source: train/research/SUDOKU.md; train/tools/sudoku_proto.py. Synchronous-round
  statistics in Section 2 measured on the existing test split (n=200/tier) for this doc.

# RESEARCH50: chess beyond imitation — search-distilled policy, legal-masked decoding, Expert Iteration at tiny scale

Status: SPEC, NOT_RUN. No code in this note is measured; every number below is
either a measured local result (labelled LOCAL), a cited primary (labelled with
its source), or a pre-registered target/gate (labelled TARGET). Decisive
experiment in §6; kill criteria in §7. If §6 fails, the conclusion is "stop",
not "scale sims blindly".

## 1. Local baseline (measured)

Source: `train/research/CHESS.md`, `train/tools/chess_proto.py`. CPU-only
prototype: Stockfish-19 depth-10 labels on 14,000 train / 600 held-out
positions from biased-random games, 220 brute-force-verified mate-in-2
puzzles. Arms: 500 steps × batch 64, board transformer with from/to/promo
pointer heads (`ChessNet`, `chess_proto.py:377`), 664,968 params for the
legality arm.

| arm | legal | top1 vs SF d10 (n=600) | mate-in-2 |
|---|---|---|---|
| heuristic (greedy capture/check) | 1.000 | 0.410 | 0.318 SF-defence / 0.0136 adversarial (3/220) |
| chess LM, unmasked greedy | 0.172–0.178 | 0.073–0.075 | 0.000 (0/220) |
| chess LM + legality aux (BCE, w=1.0) | 0.178 | 0.073 | 0.000 (0/220) |
| chess LM, **legal-masked argmax** | 1.000 by construction | **0.343** (mean rank of SF-best 7.49, median 3.0, ~30 legal/position) | **0.000 (0/220, brute-force adversarial)** |

Reading of the baseline (LOCAL, `CHESS.md:30`):

- Masking quadruples top1 (0.073→0.343) and makes legality exact. The wall is
  **ranking quality**, not legality and not the aux head (aux was inert:
  +0.6pt legal).
- The masked net still trails the greedy heuristic floor (0.343 < 0.410) on
  SF-bestmove agreement, and solves 0/220 mate-in-2 against *every* defence,
  where the heuristic solves 3/220 adversarially. Mate-in-2 is a search-shaped
  task: a 1-ply policy must implicitly quantify over all replies. Imitation of
  depth-10 labels at 32k examples/arm has not installed that operator.
- TODO-IDEAL-350 S05 records the open fork exactly: "masked decoding top1
  0.343 on 600 — scale data ×10–50 or do not continue" (`TODO-IDEAL-350.md:377`).

**Question this spec answers:** at our fixed tiny budget, does a
search-improvement loop (Expert Iteration) beat more imitation, i.e. does the
self-play iteration curve rise above the supervised init it starts from?

## 2. Primaries and what they licence at tiny scale

1. **Silver et al., AlphaZero, *Science* 2018 (arXiv:1712.01815).** Net
   `f_θ(s) = (p, v)`; MCTS returns root visit counts `π` as an improved policy;
   self-play games supply (s, π, z) with z ∈ {−1, 0, +1}; loss
   `l = (z − v)² − πᵀ log p + c‖θ‖²`. Search replaces rollouts with the value
   net at leaves and uses the policy net as the MCTS prior (PUCT selection).
   Licence: the *form* (p, v) + visit-count targets + outcome value target is
   the whole algorithm; domain knowledge enters only through the rules
   (here free: python-chess is an exact simulator, so **no learned model —
   AlphaZero, not MuZero**, Schrittwieser et al. 2020, arXiv:1911.08265).
2. **Anthony, Tian & Barber, Expert Iteration, NeurIPS 2017
   (arXiv:1705.08439).** EXIT: apprentice = net, expert = search guided by the
   apprentice; iterate (self-play with apprentice → expert targets on visited
   states → retrain apprentice → expert improvement). Learning rate is
   controlled by (a) the expert–apprentice performance gap and (b) how closely
   the new apprentice fits the expert. Validated tabula rasa on Hex vs the
   Olympiad champion MOHEX 1.0. Licence: frames our loop exactly and gives the
   two failure modes to instrument — if the expert is not actually stronger
   than the apprentice at our sim budget (gap ≈ 0), iteration cannot help,
   whatever the training does.
3. **Danihelka et al., Policy Improvement by Planning with Gumbel AlphaZero,
   ICLR 2022.** PUCT/MCTS does not guarantee policy improvement unless every
   root action is evaluated; Gumbel root selection + sequential halving
   restores the guarantee at very small sim counts (MiniZero reports
   significant play with as few as 2 simulations, Wu et al. 2024,
   arXiv:2310.11305). Licence *and warning*: at 16–64 sims/step the plain PUCT
   expert may merely echo the prior. Gumbel is the designated pivot (§7), not
   the v1 build — one expert at a time, no confound.
4. **Wu et al., MiniZero, 2024 (arXiv:2310.11305).** On 9×9 Go / 8×8 Othello:
   more simulations → higher performance; **progressive simulation** (ramp the
   sim budget as the net improves) beats any fixed budget at equal compute.
   Licence: sims start low and ramp with iteration (§4), instead of spending
   the budget evenly.
5. **Braun, Engineering Efficient Self-Play Chess, 2026 (arXiv:2609.37447).**
   The only published limited-compute chess datapoint we have: 8-GPU node,
   2.5 days, 6.32M-param net, 3.25M self-play games, ~10¹¹ simulations →
   1,658 benchmark Elo policy-only, 2,328 at 100 searches/move, 3,251 at
   100,000. Two lessons transfer, the scale does not: (a) search adds Elo
   monotonically but the searched-vs-policy gap is the expert improvement
   signal EXIT needs; (b) "cheap searches that mostly repeat the network's
   preference produce many positions but little new policy information" —
   throughput of *games* is not the metric, expert–apprentice gap is.
6. **Rosin, Multi-armed bandit nested Monte Carlo search, 2011** — kept as the
   cheap-expert fallback: nested search levels reuse rollouts and can act as
   an expert at a fraction of PUCT cost on a CPU Rules engine. Only invoked if
   §7's pivot triggers.
7. **KataGo (Wu, 2019)** — auxiliary targets and fast/full search scheduling;
   cited for one borrow only: keep the value target and an outcome-sign
   diagnostic. No KataGo machinery in v1 (ponytail: rules are exact and free,
   budget is tiny).

What none of the primaries licence: expecting AlphaZero strength. Braun's
smallest searched datapoint (100 searches/move, policy-only already 1,658 Elo)
sits ~10⁵–10⁶× above our per-iteration sim budget (§5). Our claim is narrower
and falsifiable: **the iteration curve bends up from the supervised init at
all**. That is an EXIT-gap claim (primaries 2–3), not a strength claim.

## 3. Construction (AlphaZero-lite, reuse-first)

Reuse, do not rewrite: `ChessNet` trunk and pointer heads from
`chess_proto.py` (parameter shapes taken from the existing checkpoint
`runs/chess_proto/chess_lm_legality.pt`, 664,968 params — not the class
defaults), `encode_rows` encoding, the 20 hand-written openings and
`biased_move` start generator, the 600-position held-out set, the 220-puzzle
set and both evaluation protocols (SF-defence and brute-force adversarial).

Three additions, nothing else:

1. **Value head** (new, ~d² params): pooled trunk output → MLP → `tanh`,
   `v ∈ [−1, 1]` from the side-to-move POV, matching z ∈ {−1, 0, +1}.
2. **Masked policy**: for position s with legal moves L(s), prior
   `p(a|s) ∝ exp(logp_from(a) + logp_to|from(a) + logp_promo(a))` over a ∈ L(s)
   only (the exact scoring already used for masked decoding,
   `masked_scores_for`, `chess_proto.py:583`). Illegal moves get probability
   exactly 0 in priors, search expansion, training softmax and act selection.
   Training loss is computed on this renormalised masked softmax — the
   supervised arms trained with unmasked CE on from/to heads, which spends
   capacity ranking illegal moves; masked CE is part of the intervention and
   is applied identically to the matched-supervised control arm (§6) so the
   comparison isolates *search*, not the mask.
3. **MCTS (PUCT)** over python-chess with the net as prior+leaf evaluator:
   selection `argmax_a Q(s,a) + c_puct · P(s,a) · √ΣN / (1 + N(s,a))`,
   `c_puct = 1.25`; terminal nodes score by rule (mate −1 for the mated side,
   stalemate/draw 0) with no net call; leaf evals batched across concurrent
   games (below). Root visit counts `N(a)/ΣN` are the policy target π.

Phase 0 (value-head init, one-off): freeze the supervised trunk/policy
heads from the existing checkpoint; train only the value head on the already
labelled SF evals (`eval_cp`/`mate` stored by `label_one`,
`chess_proto.py:121`: mate→±1, else target `tanh(clip(eval_cp,±1000)/400)`),
≤200 steps. This gives iteration-0 an expert whose leaves are not random.
The control arm (§6) gets the identical phase 0.

## 4. The loop (one iteration = EXIT round)

```
net_i ──self-play──▶ games ──▶ D_i = {(s, π_MCTS(s), z_STM(s))} ──train──▶ net_{i+1}
            ▲                                                              │
            └──────────────────── expert improvement ──────────────────────┘
```

- **Self-play actors:** K=32 games in lockstep per ply-batch so leaf evals
  batch on GPU; tree/rule work on CPU (20 cores, §5). Starts: 70% from the 20
  openings (2–8 plies), 30% midgame starts from the existing biased-random
  position pool (decisive outcomes arrive sooner; shorter games = more
  finished z per sim-hour). Temperature τ=1 for the first 20 plies of each
  game, then greedy on visit counts; root Dirichlet(α=0.3) noise mixed at
  ε=0.25 is **off in v1** if τ-exploration already yields outcome diversity
  (check at the pilot gate, §5) — one exploration mechanism, not two.
- **Termination:** checkmate, stalemate, 75-move, fivefold repetition,
  insufficient material (python-chess `is_game_over`); hard cap 200 plies →
  z=0 flagged truncated. No resignation in v1 (early value heads resign
  wrongly); if truncated fraction > 20% at the pilot, shorten via midgame
  start mix before touching anything else.
- **Replay:** ring buffer, cap 1M positions, store (fen, π over legal moves
  as move-UCI→weight, z from STM POV at s). Sample uniform; v1 keeps all
  iterations' data (no prioritisation — Braun/KataGo replay tricks are
  explicitly deferred).
- **Training:** warm-start from net_i; loss
  `L = (z−v)² − Σ_a π_a log p_masked(a|s) + 10⁻⁴‖θ‖²` (Silver et al. form);
  fixed steps per iteration (§6 arms match this exactly).
- **Sims schedule (progressive, MiniZero licence):** iter 1–2: 32/move;
  iter 3–4: 64/move; only if the §6 curve is rising, iter 5+: 128/move.
  Eval-time search is reported separately from policy-only play, always.

## 5. Budget (measured hardware, estimated throughput — pilot-gated)

Measured locally 2026-12-13: 2× consumer GPUs (RTX 5070 Ti 16 GB +
RTX 5060 Ti 16 GB), 20 CPU cores, 62 GB RAM. The 665k-param net is trivially
small for either card; the bottleneck is CPU tree traversal + python-chess
move generation, not GPU FLOPs. (The prototype's CPU training was
500×64 steps in ~157s masked-retrain / 426s train-eval, `CHESS.md:20,31`.)

Iteration cost model (no invented throughput):

```
sims/iter      = N_games × avg_plies × S
sims/iter @ N=1000 games, ~60 plies:  S=32 → 1.9M    S=64 → 3.8M    S=128 → 7.7M
wall/iter      = sims/iter / measured_sims_per_s   (pilot gate decides N and S)
```

**Pilot gate (task 1, before any training):** time 100 self-play games at
S=32 with the batched-leaf actor; record sims/s, games/hour, truncated
fraction, outcome distribution (W/D/L), root-visit entropy, and
searched-vs-policy move agreement. Set N_games so one iteration ≤ 90 min
wall; predicted range at plausible CPU MCTS rates (10²–10³ sims/s/core over
~16 actor cores) is 20–90 min/iter at S=32 — the pilot replaces this guess
with a number. If measured throughput forces N < 300 games/iter, shrink the
board-side ambition (midgame starts, shorter cap) before shrinking S below
32; below S=16 the PUCT expert is not credible (primary 3) and the spec
pivots to Gumbel/NMCS rather than running a fake EXIT.

Reference scale check: Braun (primary 5) spent ~10¹¹ sims total; six
iterations here spend ~10⁷. We are testing the *sign* of the EXIT gap at
~10⁻⁴ of that budget, against a supervised init that already sits at masked
top1 0.343. That is the honest scope.

## 6. Decisive experiment (pre-registered)

Arms, all starting from the identical phase-0 supervised init (§3),
identical masked-CE training, identical gradient steps per iteration:

- **A1 — EXIT:** §4 loop, 4 iterations (S: 32, 32, 64, 64).
- **A1-ctl — matched supervised:** same steps per iteration on fresh
  Stockfish d10 labels (same generator/label pipeline as the prototype;
  new positions each round, matched count to A1's positions consumed).
  This arm exists so "more training" cannot impersonate "search signal".
- **A0 — init, frozen:** the §1 masked baseline (top1 0.343, mate2 0/220).

Frozen evaluation after every iteration, both arms, same code paths:
(1) masked top1 vs SF d10 on the held-out 600 (policy-only, no search);
(2) mate-in-2 on the 220 puzzles, **brute-force adversarial primary**
(heuristic reference 3/220; SF-defence protocol reported alongside, never
substituted); (3) searched-policy (eval-time S=64) match vs A0 checkpoint,
100 games colours-swapped, Elo with 95% CI; (4) searched-vs-policy-only
self-match delta (the EXIT expert-gap instrument, primary 2);
(5) value diagnostics: sign accuracy and MSE of v against realised z on
held-out self-play games.

Noise floors (n=600: SE ≈ 1.9pt at p≈0.34; n=220: 1 puzzle ≈ 0.45pt;
100-game match ≈ ±55 Elo at 95% for even scores): differences inside these
bands are ties, and ties after iter 2 are a kill (§7).

**PASS (continue past iter 4):** all of — A1 masked top1 ≥ 0.443
(A0 + 10pt, and > heuristic 0.410) by iter ≤ 3; A1 mate2-adversarial ≥ 10/220;
A1 Elo vs A0 ≥ +50 with CI excluding 0; A1 top1 ≥ A1-ctl top1 + 5pt at matched
steps; instrument (4) > 0 (searched play beats policy-only play).
**Primary metric is the match Elo (3)**, because style drift can move SF-top1
agreement while playing strength rises; top1/mate2 are the mechanism checks.
Divergence (Elo up, top1 down) is reported as such, not rounded into a pass.

## 7. Failure modes, pivots, kill criteria

| observed | meaning | action |
|---|---|---|
| searched ≈ policy-only (instrument 4 ≈ 0) at S=32–64 | expert gap ≈ 0; search echoes the prior (primaries 2,3,5) | one pivot: Gumbel root (primary 3) or NMCS expert (primary 6) on puzzles+self-play; if gap still 0, kill |
| top1 rises, mate2 stays 0/220 through iter 3 | generic self-play rarely visits forcing mate lines | stage-2 only: puzzle positions + mate-threat positions as self-play starts (dense expert targets); goalposts unchanged |
| Elo rises, SF-top1 falls | strength/style drift from SF labels | not failure; report divergence, Elo governs PASS |
| value collapse: v→0, most games drawn/truncated | outcome signal too sparse at this start mix | raise midgame-start share, lower ply cap; if truncated >20% persists, kill (§4 pilot rule) |
| A1 ≈ A1-ctl at matched steps | gains were "more training", not search | kill the EXIT claim; keep masked-CE finding only |
| pilot throughput < 300 games/iter at S=32 | CPU/python-chess bound | do not drop S below 16; either fund a faster search core (out of scope) or kill |

**KILL (stop, write the negative result):** after iter 2, A1 top1 ≤ A0 + 2pt
AND Elo vs A0 ≤ 0 (CIs overlapping 0), or A1 = A1-ctl within noise at iter 3.
A negative here is informative and final for this budget: it says the binding
constraint is data/optimisation scale (the §1 diagnosis), and the ×10–50
supervised scale-up in TODO S05 becomes the only honest next fork.

Explicitly out of scope v1: learned dynamics/MuZero (rules are exact and
free), symmetry augmentation (mirror+castling-swap is legal but a bug farm;
defer), resignation, replay prioritisation, KataGo auxiliaries, tabula-rasa
from-random arm (stage-2 purity check only if PASS), any change to `src/`
(the prototype lives in `train/tools/`, unwired to the product training path).

## 8. Tasks (each with its acceptance command)

1. **Pilot throughput gate.** `tools/chess_search.py pilot --games 100 --sims 32`
   → prints sims/s, games/h, truncated %, W/D/L, visit entropy. Accept iff
   projected iter ≤ 90 min at N ≥ 300 games; else §7 row 6.
2. **MCTS correctness.** Unit checks (no training): masked priors sum to 1
   with 0 on every illegal move; on constructed mate-in-1 positions the
   searched move is mate at S=16 even with the phase-0 net (terminal scoring
   is rule-based, so this tests backup, not the net); visit counts sum to S.
3. **Phase 0.** Value-head-only training on stored SF evals → `ckpt_iter0.pt`;
   accept iff held-out value sign accuracy vs SF eval sign ≥ 0.70.
4. **EXIT loop + control arm.** `tools/chess_search.py run --arm exit|ctl
   --iters 4` writing per-iteration JSONL (the §6 metrics, frozen protocol).
   Accept iff both arms complete 4 iterations within the §5 budget envelope.
5. **Verdict.** Apply §6 PASS / §7 KILL mechanically to the JSONL; no
   post-hoc metric swaps. Record outcome in this file's successor note
   either way (negative results are results: `NEGATIVE_RESULTS.md` rule).

## References

- Silver, Hubert, Schrittwieser et al. Mastering Chess and Shogi by Self-Play
  with a General Reinforcement Learning Algorithm. *Science* 2018.
  arXiv:1712.01815.
- Anthony, Tian, Barber. Thinking Fast and Slow with Deep Learning and Tree
  Search (Expert Iteration). NeurIPS 2017. arXiv:1705.08439.
- Danihelka et al. Policy Improvement by Planning with Gumbel AlphaZero.
  ICLR 2022.
- Schrittwieser et al. Mastering Atari, Go, Chess and Shogi by Planning with
  a Learned Model (MuZero). ICML 2020. arXiv:1911.08265. (Cited for the
  negative: not needed when rules are known exactly.)
- Wu, Guei, Peng et al. MiniZero: Comparative Analysis of AlphaZero and
  MuZero on Go, Othello, and Atari Games. 2024. arXiv:2310.11305.
  (Progressive simulation; low-sim Gumbel behaviour.)
- Braun. Engineering Efficient Self-Play Chess: Search, Replay, and
  Throughput Under Limited Compute. 2026. arXiv:2609.37447.
- Rosin. Multi-armed bandit nested Monte Carlo search. 2011. (Fallback
  cheap expert.)
- Local: `train/research/CHESS.md` (masked 0.343 / heuristic 0.410 / mate2 0),
  `train/tools/chess_proto.py`, `train/research/TODO-IDEAL-350.md` S05.

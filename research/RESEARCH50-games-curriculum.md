# RESEARCH50 — Self-play verifiable-games curriculum (decomp / Cicada / logic / chess / sudoku / puzzles)

Bold claim, stated so it can die: **one sequential curriculum over the existing
five verifiable games teaches transferable procedures, if and only if each
level is gated on a checker-verified intermediate artifact (copy, one-step
trace, certificate, chain prefix) before any downstream spend.** The
alternative reading of the same evidence is that these are five unrelated
memorization tasks. This spec is built to force that fork at the cheapest
level possible (L0/L1), not after a full run.

## 1. Evidence base (measured, do not re-derive)

| Game | Best measured result | Mandatory baseline that beats / ties it | Binding constraint (measured) |
|---|---|---|---|
| DECOMP (`DECOMP-GAMES.md`) | L5 recovered-C: compile 0.958, behaviour 0.000 (n=53 test); immediate exact-seq 0.000, per-position 0.236 | NN-copy behaviour 0.167 (O0-none); mode F1 0.613 (L3) | Slot-identification of `$`-immediates in unseen disassembly. 10x data (2470 binaries) fixed syntax (0.833→0.958), not constants. 300-step/256-example repair: behaviour still 0.000, compile worsened |
| CICADA (`CICADA-GAMES.md`) | v1 multitask TOOL exact 0.000 all stages (1200 steps); v2 S1-only, candidate SEP-adjacent: 0.813 (ROT 0.935, VIG 0.922, XOR 0.604) | ROT dictionary attack 1.000 on ROT subset, 0.287 aggregate | Copy distance/fidelity. Shrink 115→52 tokens + stage-wise training: 0.000→0.813. v2 correctly STOPPED downstream at gate <0.90 |
| LOGIC (`LOGIC-GAMES.md`) | ENT rand 56.0% direct (≈majority 50%); SAT cert-verify 29.9% rand; KK exact ≤4% rand. All comp splits ≈0–2% | Majority 50–98% per split | Search procedure absent: train loss 0.000 + eval at majority = memorized instances. ENT cert-valid\|correct 0.0%; KK 0% comp. Direct and CERT arms both fail every gate |
| CHESS (`CHESS.md`) | Masked decoding: legal 1.000 (by construction), top1 0.343, median rank 3.0; mate-in-2 0/220 adversarial | Greedy heuristic top1 0.410; heuristic mate-in-2 0.0136 adversarial (vs 0.318 single-defence protocol) | Ranking quality at scale: 500 steps × 64, loss ≈5.25. Legality aux inert (+0.6pt). Needs legal-masked decoding + 10–50x compute |
| SUDOKU (`SUDOKU.md`) | Plain exact 0/800, cell 0.660; loop exact 0/800, cell 0.481; loop pass curve flat, conf≥0.85 fraction 0.000 at P1 (never engages) | Singles propagation: T1 1.000, T2 0.930, T3 0.625, T4 0.500 exact | 120 steps (<1 epoch) — hypothesis untested, but loop-as-scratchpad showed zero engagement signal |
| ABSTRACT (`ABSTRACT-PUZZLES.md`) | 5000 steps GPU: seen exact 0.62–0.65, held-out families 0.000, transfer 0.000 (both seeds, both arms) | Copy floor cell 0.71 held-out | Memorized seen families; zero rule induction at scale. The only result proving "more steps alone" does not create transfer |

Three cross-game facts drive the design:

1. **Every exact-output task is at or below a non-neural baseline.** Mode,
   NN-copy, dictionary attack, greedy heuristic, singles propagation — each
   exists, is cheap, and must be in the gate table or the gate is meaningless.
2. **Train loss →0 with eval ≈ baseline is the recurring signature**
   (LOGIC all arms, DECOMP L4 TF 0.988 vs behaviour 0.000, CICADA v2 S1
   loss ~0 at plateau 0.813, ABSTRACT seen 0.62 / held-out 0.000). The model
   emits fluent templates; the *procedure* (copy the right slot, propagate,
   search) never installs from answer-only supervision.
3. **The one large jump in the whole corpus came from representation +
   staging, not scale:** CICADA S1 0.000→0.813 by moving the candidate
   adjacent to SEP and training stage-wise. DECOMP L5 shows the converse:
   10x data with the copy problem unfixed moved compile but not behaviour.

## 2. Common protocol (applies to every level; deviations void the gate)

**Reward grammar.** Binary checker pass is the only terminal reward. Shaped
partial credit is allowed *only* from checker-verified sub-artifacts, never
from teacher similarity:
- DECOMP: compile-pass (0.2 of episode reward) + fraction of 32 held-out
  probes matching (gate still requires all-32).
- CICADA: verified stage-prefix length (S1 pass unlocks S2 reward; CHAIN
  flag reward = 1 only if every stage verifies).
- LOGIC: reward 1 iff answer correct **and** certificate valid (minimal
  cited premise set / assignment verifies all clauses / per-statement truth
  consistent). Correct-with-invalid-cert scores 0 — this kills the measured
  ENT failure mode (correct VALID claims, 0% valid certs).
- CHESS: masked-decoding rank features only (legal = 1 by construction,
  never a reward); mate credit only under the adversarial protocol (every
  defence checked), never single-engine defence.
- SUDOKU: per-pass cells matching the propagation-oracle commit (singles
  step), not the final solution; exact-solution is the gate.

**Self-play loop (STaR/rejection-sampling, the only training signal beyond
seed SFT).** At each level: sample k=8 traces from the current policy at
temperature 1.0 → keep only checker-passing traces → SFT on kept traces +
equal mass of generator-seed gold traces → repeat. Diagnostic repair data
(checker first-mismatch input/output appended to prompt) must be generated
at ≥10k examples before it is allowed to count as a lever — the DECOMP L5
repair arm (300 steps, 256 examples, behaviour 0.000, compile 0.792) is the
measured proof that repair below that scale is inert, and re-running it
under 10k examples is prohibited by this spec.

**Splits.** Compositional split = unseen *combinations* of seen tokens
(hold out name×predicate pairs, givens-pattern × solution, constants ×
template), never unseen tokens. LOGIC's comp split held name tokens M16–31
whose embeddings were untrained — that confounds grounding with search and
must not be repeated. Rand-test and comp-test are both reported; a level
passes only on comp.

**Baselines in every gate table.** Mode/constant, NN-copy, and the
game-specific scripted solver (ROT dictionary, LOSSY singles propagation,
greedy chess heuristic, brute-force closure for ENT). Beating majority is
never sufficient.

**Staging rule (from CICADA v2).** Levels run sequentially with checkpoint
init carried live→next. No multitask training above L3, and L3 multitask
only after every component level has passed its gate solo. A failed gate
STOPs downstream spend at that level (kill criteria §4) — no CHAIN-style
composition attempts on failed primitives.

**Budgets.** Reference points measured in-repo: ABSTRACT 5000 steps ≈ 273 s
GPU/arm; CICADA S1 2400 steps ≈ 2341 s CPU; CHESS 500 steps × 64 ≈ 426 s CPU.
This curriculum assumes GPU or a quiet machine (load1 < 20 at launch);
CPU-contended runs are the measured cause of three of the six failures
above and any result collected at load1 ≥ 40 is void, matching the existing
`decomp_proto.py` load guard.

## 3. The curriculum

### L0 — Copy and grounding (prerequisite; the fork)

Games instantiated as pure copy tasks, answers = exact sequences copied from
input slots:
- DECOMP: emit the `$`-immediates of `<main>` in first-appearance order
  (the L3 task, isolated; no arithmetic, no branch count).
- CICADA: emit the LSB candidate string (S1 v2 layout, candidate last,
  SEP-adjacent), including XOR cases with nibble-pair byte tokens.
- LOGIC-ENT: emit premise tuples verbatim in input order (names/predicates
  from the seen-token pool; comp split holds combos).
- SUDOKU: emit the givens grid unchanged (loss on blank cells only is *not*
  used here; the task is identity copy under the plain vocab13 format).
- CHESS: emit the from/to squares of a *named* legal move present in input
  (pointer task, masked scoring).

Checker: exact sequence match. Gold sanity must be 1.000.

**Gate (all five, comp split, n≥300/game): exact ≥ 0.95 and ≥ NN-copy + 0.10.**
Per-position (non-exact) scores are reported but cannot pass the gate —
DECOMP L3 showed F1 0.52 model vs 0.61 mode vs 0.69 NN, i.e. partial copy is
exactly where baselines win.

**Transfer hypothesis H0:** copy fidelity is the shared primitive. CICADA
v2 (distance shrink → +0.813) and DECOMP (0.236 immediate accuracy →
behaviour 0.000) are the same lesion in two games. If H0 holds, L0 training
alone should move DECOMP immediate-position accuracy from 0.236 toward
≥0.90 and CICADA XOR exact from 0.604 toward ≥0.90 *before* any L1 training.

**Kill criteria:** if any game < 0.80 after 2x the L0 step budget
(2400 steps/game reference), STOP the curriculum. Fix representation first —
pointer/copy head for DECOMP and CICADA-XOR, nibble-pair tokens, candidate
placement — and re-run L0 only. Proceeding to L1 on a failed copy primitive
is the measured DECOMP-L4/L5 failure repeat.

### L1 — One-step propagation / simulation (trace before answer)

Each game reduced to a single licensed step, emitted as a verified trace
line(s) *before* the answer; direct-answer arm is run once at this level as
the ablation (LOGIC measured direct ≈ cert at answer-only; the claim to test
is trace > direct, not cert-format > direct-format):

- SUDOKU T1 only: emit the singles-propagation trace (one forced cell per
  line), checker replays each line against the oracle commit set.
- ENT 1-step: emit the single rule application (R1–R9) that derives the
  conclusion, cert = premise indices; checker verifies the cited set alone
  derives it and is minimal.
- DECOMP fam0 affine only (`3*x+7` class): emit recovered C `int f(int x)`
  (L4 checker verbatim: gcc -O0 -std=c11 -fno-builtin, 32 probes); source
  families restricted so structure is trivial and only constants vary.
- CICADA ROT only: emit header params then plaintext (S2 with oracle-free
  header from own S1 output is deferred to L3; here header is in input).
- CHESS mate-in-1: masked decoding, emit the mating move; checker =
  `is_checkmate` after the move (constructive corridor family, no-mate-in-1
  control positions included as negatives).

**Gate (comp split):** trace-valid-and-correct ≥ 0.90 of episodes (SUDOKU
replay-valid; ENT cert-valid|correct; DECOMP behaviour ≥ 0.80 on fam0 —
deliberately below the L4 0.50-overall gate because dials are off here;
CICADA ROT exact ≥ 0.95 to match the dictionary baseline 1.000 within 5pts;
CHESS mate-in-1 ≥ 0.80 masked). Direct arm must trail trace arm by ≥10pts
or the trace hypothesis is recorded as falsified at L1 (see §4).

**Transfer hypothesis H1:** one-step verified traces are the composable
unit. Sudoku singles-trace → ENT derivation lines (both are local rule
application over a symbolic state); DECOMP fam0 recovered-C → fam3 xor-mix
structure (simulation generalizes over constants once copy is installed).

**Kill criteria:** trace-valid ≥0.90 but exact/behaviour still < 0.50 after
2x budget → the step unit is wrong (too large); split the trace finer
(SAT-style per-clause lines) once, then kill the level. If trace arm ≤
direct arm + 2pts at matched compute → trace-before-answer is dead as a
general lever; L2+ revert to answer+checker-rejection training only and
the unifying claim weakens to per-game STaR (recorded, not hidden).

### L2 — Bounded search with certificate

- SAT planted, nvars 6–8 (seen tokens; comp = unseen clause combos):
  emit assignment with per-clause satisfaction ticks; checker verifies all
  clauses. UNSAT claims carry no proof obligation (v1 convention, kept);
  gate is on SAT-claim precision and cert-validity.
- KK k=3: emit per-statement truth tokens *before* roles; checker verifies
  truth under claimed assignment and assignment uniqueness (generator
  brute-checks == planted, as built).
- SUDOKU T2 (pairs): trace extends to pair elimination then singles;
  oracle replay as L1.
- CHESS mate-in-2 *single-defence protocol for training reward only*;
  gate measured adversarial (see L3).
- DECOMP branchy ternary (fam2) recovered-C; ternary structure was the
  measured compile-failure source at L4 (garbled `(x^7)*x+(*x...`).

**Gate (comp split):** SAT cert-valid ≥ 0.90 of SAT claims (measured rand
29.9% / comp 0% — this is the bar that matters) and precision ≥ 0.95;
KK exact ≥ 0.50 comp (measured 0.000); SUDOKU T2 exact ≥ 0.70 (baseline
singles 0.930 is *not* the gate here because T2 requires pair steps the
singles solver lacks — gate is exact ≥ 0.70 **and** trace-replay-valid
≥ 0.90); CHESS mate-in-1 ≥ 0.90 masked held-out; DECOMP fam2 behaviour
≥ 0.50 across none/xor dials (L4 gate, fam2 slice).

**Transfer hypothesis H2:** certificate emission transfers across search
tasks (SAT assignment-checking ↔ KK truth-before-role ↔ Sudoku oracle
replay): the shared skill is *verifying a candidate against all constraints
before committing*, which answer-only training never rewards.

**Kill criteria:** any family comp exact < 0.20 after 2x budget with
rand ≥ 0.70 (memorization signature, LOGIC pattern) → kill that family's
trace design; replace with explicitly-sized search (iteration budget /
loop passes with oracle commit — the SUDOKU loop arm's untested hypothesis,
now testable because L1 installed the one-step unit it lacked). Sudoku
specific: if loop passes again show conf≥0.85 fraction ≈ 0 at P1, the
loop-commit mechanism is dead, not the budget.

### L3 — Composition and chains (self-play compounding)

Only entered with L0–L2 green. Own outputs feed forward; errors compound
by construction and the checker credits verified prefix length.

- CICADA CHAIN as built (own S1 header → S2 → flag), plus S3 with the
  factor-tool line in input (Pollard-rho output as tool text, labelled
  tool-assisted — never claim factoring from decimal alone; measured 0.000).
- DECOMP full L4 dials (xor + dead, O0/O2): recovered-C, behavioural
  equivalence makes dials free *if* L2 fam2 passes.
- SUDOKU T3 (pointing/X-wing traces) and T4 (search: emit a branching cell
  + value, checker verifies the branch is on a shortest solving path —
  oracle-guided, since T4 singles baseline is already 0.500).
- CHESS mate-in-2 adversarial gate (every defence; constructive family,
  Stockfish d12 `mate==2` verified).
- LOGIC multi-premise: ENT minimal-cert derivation over ≥3 steps;
  counterfactual pair-consistency (swap one ALL flips VALID→INVALID;
  pair must flip) ≥ 0.80 (measured 1.5% direct / 0.0% cert).

**Gate:** each game's L3 metric ≥ its scripted baseline + 10pts **and**
≥ the pre-registered absolute bar: CICADA CHAIN flag exact ≥ 0.50 (v1 gate,
never retested because v2 stopped — this is its first honest run);
DECOMP behaviour ≥ 0.50 none / ≥ 0.30 xor (L4 gates, unchanged);
SUDOKU T3 exact ≥ 0.30 with replay-valid ≥ 0.90 (singles baseline 0.625
exact is the number to justify *trace* value via validity, not exact alone);
CHESS adversarial mate-in-2 ≥ 0.30 (heuristic is 0.0136; 0.50 was the
single-defence-era gate and is recorded as miscalibrated);
ENT pair-consistency ≥ 0.80.

Ablation at L3 (the only multitask ablation): sequential-init vs
from-scratch multitask at equal total steps. Claim: sequential wins by
≥10pts on CHAIN flag exact. If it does not, staging is ceremony and L4
drops the sequential requirement.

**Transfer hypothesis H3 (the unification test):** training L1–L2 on
games {Sudoku, ENT} raises held-out L3 performance on {CICADA CHAIN,
DECOMP-xor} versus a matched control trained only on those games' L0.
Measured as a zero-shot probe *before* L3 training on the target games.
This is the single experiment that separates "curriculum" from
"five separate STaR runs".

**Kill criteria:** H3 probe delta ≤ +2pts on both target games → the
unified-curriculum claim is dead; publish per-game results and stop
claiming transfer. Any single game's L3 gate missed by >20pts after 2x
budget kills that game from the curriculum (it continues standalone, not
as evidence for unification).

### L4 — Self-play generator ratchet (adversarial curriculum control)

The solver now also proposes instances; a checker verifies solvability and
uniqueness (Sudoku dig-to-unique ≤2 solutions; chess constructive
no-mate-in-1 + forced mate-in-2; CICADA seeded stages; DECOMP params →
formula-verified 500/500 standard; LOGIC planted/brute-checked uniqueness).

Controller: bandit over difficulty dial cells (givens count, prime bits,
- O0/-O2 × dial, mate depth, clause ratio). A cell is sampled for training
only when the solver's checker pass rate on freshly generated instances
from that cell is in [0.30, 0.70]; cells above 0.70 ratchet harder, below
0.30 ratchet easier. Self-generated instances are capped at 50% of any
training batch; the other 50% is always the frozen generator-seed pool —
this prevents the measured self-distillation collapse (train loss 0,
eval = majority) from becoming the training distribution.

**Gate:** solver pass rate on the *frozen held-out generator pool* (never
self-generated) improves ≥10pts over its L3 checkpoint at equal steps,
on ≥3 of 5 games. Self-generated-pool improvement alone does not count.

**Kill criteria:** proposer produces checker-pass instances at <50% yield
(measured references: chess constructive yield 4.1% of attempts — if
generation cannot be made cheap, L4 chess is dropped, not subsidized);
or frozen-pool delta ≤ +2pts while self-pool delta ≥ +10pts (generator
gaming) → L4 is dead, revert to fixed generator dials.

### L5 — Transfer exam (never trained)

Frozen exam, run once, on combinations no level trained:
- ABSTRACT held-out families (d,g,h,i,k) + transfer pairs — the measured
  0.000 wall; zero-shot only.
- Sudoku T4 search traces; chess mate-in-3 (masked, adversarial);
  CICADA audio-spectrogram/binary stage (the deferred decomp-tying stage);
  DECOMP O2-branchy recovered-C; LOGIC comp split with k=4 inhabitants.

**Gate (claim-level, not per-level):** exact > 0.30 on ≥2 exam families
where the L0-only control scores 0.000, **or** the H3-style cross-game
probe shows ≥ +10pts transfer on ≥2 held-out games. Anything less and the
correct conclusion is per-game competence without unification — which,
given ABSTRACT's seen-0.62/held-out-0.000 result, is the null hypothesis
this whole spec is trying to beat.

## 4. Transfer matrix (hypotheses, each with its falsifier)

| From → To | Shared primitive | Falsifier |
|---|---|---|
| CICADA copy → DECOMP immediates | SEP-adjacent pointer copy | L0 fixes CICADA XOR ≥0.90, DECOMP immediate acc stays ≤0.40 |
| Sudoku singles trace → ENT lines | Local rule application + replay | L1 Sudoku replay-valid ≥0.90, ENT 1-step cert-valid\|correct <0.30 |
| SAT/KK cert → chess mate proof | Verify candidate against all constraints/defences | L2 SAT/KK pass, adversarial mate-in-2 still 0/220 at 10x steps |
| DECOMP recovered-C → Sudoku/SAT simulation | Emit executable artifact, checker simulates | DECOMP behaviour ≥0.50, Sudoku T2 replay unchanged vs L1-only control |
| L0–L2 (any) → CICADA CHAIN | Verified-prefix composition | H3 probe delta ≤ +2pts (L3 kill) |

Negative-transfer risks (monitored, not assumed away): trace emission can
collapse to template recitation (LOGIC train-loss-0 pattern — detected by
comp split, not rand); masked chess decoding hides legality learning
(never report masked legal as a result); Sudoku oracle-commit can teach
waiting-for-oracle (detected by P1 confidence: oracle-free passes must
carry the score).

## 5. Global kill criteria and decision order

Execute in order; the first triggered kill decides what is published:

1. **L0 kill:** copy < 0.80 on any game at 2x budget → representation fix
   loop (pointer head / tokens / placement). No reasoning spend until green.
2. **Trace kill:** L1 trace ≤ direct + 2pts at matched compute → traces are
   not the lever; curriculum reduces to per-game STaR with checker reward.
3. **Memorization kill (per family):** rand ≥ 0.70 with comp < 0.20 at 2x
   budget → that family's unit is wrong; one redesign (finer trace or
   sized iteration), then family exit.
4. **Unification kill:** H3 probe ≤ +2pts → five good games, no curriculum.
5. **Self-play kill:** L4 frozen-pool delta ≤ +2pts → fixed dials forever;
   self-generation is not a training source.

Success is defined narrowly so it cannot be faked by the known failure
modes: comp-split gates, scripted-baseline margins, gold-sanity 1.000 on
every checker (DECOMP gold 1.000/1.000 is the template), adversarial chess
protocol, cert-valid|correct joint reward, and the L5 exam vs an L0-only
control. A curriculum that passes its own games but scores 0.000 on L5 has
reproduced ABSTRACT-PUZZLES at greater expense, and §3 L5 says so.

## 6. Minimal first experiment (cheapest decisive slice)

Do not start at L0 across five games. Run the two-game fork first —
SUDOKU T1 trace + DECOMP fam0 copy→C — because both generators/checkers are
built (`tools/sudoku_proto.py`, `tools/decomp_proto.py`), both baselines are
scripted (singles 1.000 T1; NN-copy), and together they test H0 and H1:
L0 copy gates (immediates ≥0.95 exact; givens-identity ≥0.99), then L1
trace arms vs direct arms at matched steps on GPU. Budget reference:
5000 steps ≈ 273 s/arm measured on ABSTRACT; plan 2 seeds × 2 arms × 2
games. If the fork fails (kills 1–2 above), the remaining three games are
not spent on. If it passes, CICADA S1-XOR and ENT 1-step join as the L0/L1
confirmation pair (both generators built; CICADA v2 checkpoint protocol
exists), and CHESS enters only at L1 masked mate-in-1 with the 10x step
budget its measured loss (≈5.25 at 500 steps) demands.

Artifacts when run: `runs/games_curriculum/{l0,l1,...}/results.json` per
level with rand+comp tables, baseline columns, gold-sanity line, load1 at
launch, and the kill-criterion verdict written before any downstream level
starts. No `src/` edits until L1 passes.

## Sources (all in `train/research/` unless noted)

`DECOMP-GAMES.md` (L1–L3 fail; L4 compile 0.833/behaviour 0.000; L5 compile
0.958/behaviour 0.000, immediate acc 0.236, repair fail) ·
`CICADA-GAMES.md` (v1 TOOL 0.000 multitask; v2 S1 0.813 stage-wise,
downstream STOPPED) · `LOGIC-GAMES.md` (all gates FAIL; train loss 0.000;
cert-valid|correct ENT/KK 0%) · `CHESS.md` (masked top1 0.343 vs heuristic
0.410; mate-in-2 0/220; legality aux inert) · `SUDOKU.md` (exact 0/800 both
arms; loop never engages; singles baseline T1 1.000) ·
`ABSTRACT-PUZZLES.md` (5000-step seen 0.62–0.65, held-out/transfer 0.000) ·
`REAL-GAME.md` (Aim Trainer passes hit gates at n=50 — the corpus's one
positive, a continuous perception task; included as evidence the harness
and checker pattern work when the output is not exact discrete search).

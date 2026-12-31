# RESEARCH50: tool-use training curriculum for invisible-tool necessity (Cicada LSB)

## Verdict in one paragraph

A tiny model does not learn "use the tool" from multitask exposure to long tool
bundles. It learns three separable circuits in order: (1) copy an adjacent
candidate verbatim (induction), (2) transform using parameters copied from that
candidate, (3) emit an ACT token when the needed information is provably absent
from the raw input. ToolLLM, Gorilla and ReAct each teach one of these lessons
at LLM scale; scaled down to the 1.09M backbone of CICADA-GAMES.md they become
a stage-gated curriculum with a shrunk, SEP-adjacent, top-1 tool output, a
supervised copy span in every target, counterfactual header swaps, and a hard
stop after any failed gate. The v1 failure (RAW=TOOL=0.000, 1200 multitask
steps) and the v2 partial fix (S1 TOOL 0.813, gate 0.90, XOR 0.604) are the
evidence base; this spec is the next experiment, not a retelling.

## 1. What the primaries actually establish

### ReAct (Yao et al., arXiv:2210.03629)

Interleaved Thought-Act-Observation beats Act-only and Thought-only: actions
ground each step in external information, thoughts track state and trigger the
next action. Reported gains: +34 points success on ALFWorld and +10 points on
WebShop over imitation/RL baselines, and less hallucination/error propagation
than chain-of-thought on HotpotQA/Fever by checking a Wikipedia API.
Scaled-down lesson: for a 3-layer model, free-text Thought is a liability
(template repetition was the v1 failure mode). Keep the ReAct skeleton, shrink
Thought to one token: the ACT itself (`ACT LSB`, `ACT FACTOR`, `ACT NONE`).
Observation then arrives, copy and answer follow. No prose reasoning at any
stage.

### Gorilla (Patil et al., arXiv:2305.15334)

Retrieval-aware finetuning: the model is trained with retrieved API documents
in context, including imperfect retrieval, so it learns to read arguments out
of the document instead of memorizing API names. It surpasses GPT-4 on
APIBench functional (AST) accuracy and reduces hallucinated API calls; an
oracle retriever bounds the gain, i.e. document quality in context is a
first-order variable.
Scaled-down lesson: tool output format/position is part of the task. Train
first in one fixed, adjacent format so the copy circuit can form, then jitter
position and add distractor candidates (Gorilla-style retrieval jitter). Also:
a retriever that returns the top-1 candidate is part of the tool, not a skill
the weights must absorb (cf. ToolLLM's separate neural retriever).

### ToolLLM / ToolBench (Qin et al., arXiv:2307.16789)

16,464 real APIs, 49 categories; ChatGPT-generated instructions plus DFSDT
(depth-first search decision tree) solution paths as SFT data; a neural API
retriever at inference. ToolLLaMA reaches pass/win rates comparable to
ChatGPT and generalises to unseen APIs (APIBench zero-shot).
Scaled-down lessons: (a) train only on verified-correct solution paths:
DFSDT search is a teacher-side data generator, never an inference procedure
for this backbone; error/backtrack traces enter only as a late robustness
stage, if at all. (b) Path length is the difficulty axis: single-tool, then
intra-chain two-tool, then full chain. (c) Selection (retriever) and calling
(model) are separate components with separate gates.

### Induction heads (Olsson et al., arXiv:2209.11895, Anthropic)

An induction head completes [A][B] ... [A] -> [B], implemented by a
previous-token head plus a matching head. In-context learning ability jumps
at a phase change (visible as a loss bump) coincident with induction-head
formation; perturbing architecture moves both together; ablation removes the
ability in small models.
Scaled-down lesson: copying is a circuit that forms suddenly or not at all,
and its gradient is diluted by every other simultaneous task. A pure-copy
warmup stage is therefore not "easy data"; it is the only stage whose sole
job is to force that phase change before any transform is stacked on it.
Cicada v1's numbers are consistent with the circuit never forming: train
token accuracy 0.233/0.103/0.171 on S1/S2/S3 with perfect single-batch
overfit, i.e. memorisation worked, copying did not.

## 2. Cicada diagnosis, v1 plus v2 (do not reset to zero)

| fact | v1 (CICADA-GAMES.md:6-12) | v2 (CICADA-GAMES.md:15-24) |
|---|---|---|
| TOOL input length | 115.1 tokens, LSB source ~70 distractor tokens before SEP | 52.4 tokens (-54%), candidate-only, SEP-adjacent |
| Training | multitask S1+S2+S3, 1200 steps, batch 48 | S1-only stage-wise, 2400 steps, checkpoints |
| S1 held-out exact (n=150) | TOOL 0.000, RAW 0.000 | 0.180 @600, 0.780 @1200, 0.813 @2400 |
| Per-cipher S1 | all 0.000 | ROT 0.935, VIG 0.922, XOR 0.604 |
| Binding constraint | copy/induction never formed; loss still falling at cap | XOR byte-token single-token deletions/duplications; 1200->2400 only +0.033 despite train loss ~0 |

Corrected reading: v2 already proved shrink + stage-wise training fixes the
distractor/copy-distance failure (0.000 -> 0.813). The remaining binding
constraint is narrower: char/word copying is solved, byte copying is not.
Plausible mechanism (hypothesis, test in Stage 1): an `Xxx` byte is one
arbitrary embedding among 256 symbols, so copying an unseen byte value is
256-way memorisation per position, whereas hex chars are compositional
(16 symbols, shared across bytes). A second candidate cause is output
length (~48 tokens) slip accumulation. The curriculum below treats these as
separable with per-token and per-length metrics, and stops downstream spend
when a gate fails, exactly as v2's STOP protocol did.

Missing in both v1 and v2, and the bold addition in this spec: necessity was
asserted by construction (RAW destroys LSBs) but never tested
counterfactually. A model can score on S1 by copying a fixed-position string
without ever "needing" the tool semantically, and can fail S2 by ignoring the
header entirely. Every stage below therefore includes swap tests: same raw
input, different tool output, answer must follow the tool output.

## 3. Design principles (the bold part)

1. **Top-1 shrunk tool output, last before SEP, always.** Drop the
   strings-run and hexdump bundles entirely (do not reorder them later):
   they moved from v1's 115.1 to v2's 52.4 tokens and bought +0.813. Next
   shrink: emit only the fields the answer needs. S1: header line only
   (cipher name + params). S2: params line only. S3: `F p q` only (the
   78.4-token input accounted in v2, now from a real deterministic
   Pollard-rho/trial tool, not generator-labelled factors; the label
   "close-to-oracle" in v2 must not become a claim of tool use).
   Rule: tool tokens <= 3x output tokens; if a field is not copied or used
   by the checker, it is not emitted.
2. **Two-segment target: COPY then ANSWER.** Every target is
   `<copied tool span> | <answer>`, both supervised. This puts direct
   gradient on the copy circuit in every example (v1/v2 supervised only the
   final answer, so copy errors were only ever penalised downstream).
   Segment delimiter is a single token. Copy exactness and answer-given-
   copy-correct are reported separately at every stage, which locates any
   failure in copy vs transform vs arithmetic in one table.
3. **Counterfactual pairs are training data, not just eval.** For each
   (raw, tool) pair, a fraction of examples reuse the same raw input with a
   swapped tool output and the correspondingly swapped answer. This makes
   the tool output the only predictive feature and kills CT->PT and
   template shortcuts by construction.
4. **Fixed format first, jitter second (Gorilla).** Stages 0-4: candidate
   always SEP-adjacent, always top-1. Stage 5 introduces position jitter
   (0/20/70 distractor tokens between candidate and SEP) and 2-5 candidates.
   Jitter before the circuit exists is exactly the v1 failure.
5. **ACT is learned last, as a decision, with controls.** Stages 0-3 give
   the tool output for free (v1/v2 protocol). Stage 4 withholds it: raw
   input only, model must emit `ACT LSB` / `ACT FACTOR` / `ACT NONE`;
   the harness returns the shrunk observation only after ACT. `ACT NONE`
   controls (information already visible in raw input) are mandatory, so
   "always call" cannot pass. This is the stage that converts availability
   into necessity behaviour, and it is gated separately so a copy failure
   is never misread as a tool-choice failure.
6. **Teacher paths only (ToolLLM).** All training targets come from the
   generator/checker (decrypt==plaintext, p*q==n, extraction==planted).
   No DFSDT-style search at inference, no free-text thought. Self-generated
   (own-output) headers appear from Stage 2b onward, 20% corrupted, with
   the answer defined by the given header, so compounding is trained
   against rather than merely measured.
7. **XOR representation fix before more steps.** Replace single `Xxx`
   byte tokens with nibble-pair tokens (two hex-char tokens per byte).
   Decisive A/B at Stage 1 (same steps, same seeds): nibble vs byte. If
   nibble does not lift XOR exact by >=15 points, the upgrade path is a
   pointer/copy head, not longer training (v2 plateau is the evidence
   against "more steps").

## 4. Stage specification with gates

Common: same backbone (d160, 3 layers, 5 heads, tied embeddings, 1,090,080
params), batch 48, output-only loss except the supervised copy segment,
held-out n=150 per stage on disjoint seeds (train 900/val 100/test 150 per
existing splits), exact match as the gate metric (loss is diagnostic only).
Checkpoints at 25/50/100% of each stage budget. Replay: 10-20% of earlier
stages mixed into every later stage to prevent forgetting. Worst-case total
8200 steps, about 2.2 h at the v2 rate (~0.98 s/step); gates stop spend
early, which is the point.

### Stage 0: pure copy warmup (force induction formation)

- Data: copy tasks only, no cipher, no factoring. Copy random char strings,
  word-list sequences (205-word vocab, unseen combinations), and hex/nibble
  strings; lengths 8/24/48/80; candidate SEP-adjacent; 0 distractors in the
  first half, up to 20 in the second half. Counterfactual pairs: same
  prefix, different candidate, different copy target.
- Budget: 600 steps (checkpoints 200/400/600). Initialise from scratch.
- Gate to advance: held-out copy exact >=0.97 at length <=48 and >=0.90 at
  length 80; per-token accuracy >=0.995; candidate-position shift (0 vs 70
  tokens) drops exact by <=2 points.
- Fail action: STOP. Do not add ciphers. Debug representation/optimiser
  (nibbles, lr, depth) and rerun Stage 0 only. If pure copy cannot pass,
  no downstream result is interpretable.

### Stage 1: S1 LSB header copy (shrink + nibble A/B)

- Data: v2 S1 but header-only tool output; target = copied header segment
  then the same header as answer for S1 (copy is the task). 10% Stage 0
  replay (lengths to 80), 10% distractor insertion with candidate still
  last. XOR bytes as nibble pairs in arm A, `Xxx` tokens in arm B
  (run A first; B only if A fails, to save budget).
- Budget: 1200 steps from Stage 0 checkpoint (v2 reached 0.780 by 1200
  without warmup; warmup should move the curve left, not merely up).
- Gate: overall exact >=0.90 (original gate) AND per-cipher >=0.85,
  XOR >=0.85, per-token >=0.99. v2 reference: 0.813 overall, XOR 0.604.
- Fail action: if text ciphers pass and XOR still binds, switch to the
  pointer/copy-head branch (one arch change, stated upgrade path) and
  rerun Stage 1 only. Do not train longer: v2's +0.033 from 1200 to 2400
  steps at train loss ~0 is the plateau signature.

### Stage 2a: S2 cipher application with oracle header

- Data: oracle header (params line) SEP-adjacent + ciphertext; target =
  `copied params | plaintext`. ROT, Vigenere, XOR trained separately for
  the first third, then mixed. Counterfactual: same ciphertext, swapped
  header (different key/shift), swapped plaintext; at least 25% of examples.
- Budget: 1200 steps from Stage 1 checkpoint.
- Gate: plaintext exact >=0.90 overall, >=0.85 per cipher; header-swap
  counterfactual accuracy >=0.90 (answer follows the swapped header);
  answer-exact-given-copy-correct >=0.95 (transform, not copy, is then the
  measured locus). Also report against the scripted ROT dictionary
  baseline (v1: ROT-subset 1.000, aggregate 0.287): TOOL must beat the
  aggregate baseline, which v1 failed to do.
- Fail action: if copy passes but transform fails, add a transform-only
  micro-stage (params given in the prompt, no copy segment) before any
  self-header work. If ROT passes and XOR/VIG fail, split cipher budgets;
  do not average the failure away.

### Stage 2b: S2 with the model's own header (CHAIN-lite)

- Data: Stage 1 outputs fed forward as the S2 header; 20% corrupted headers
  (wrong params, produced by the Stage 1 model or by perturbation), answer
  defined as decryption under the given header. Mix 50/50 oracle/self.
- Budget: 1200 steps.
- Gate: exact >=0.85 with self-header; oracle-to-self drop <=5 points.
- Fail action: repair at the interface (copy segment, header format), not
  cipher training. (In v1 even the oracle-header condition was 0.000, so
  interface repair was impossible to localise; Stage 2a exists to prevent
  that ambiguity.)

### Stage 3: S3 factor-tool necessity

- Data: RAW arm = decimal n only. TOOL arm = n + `F p q` from a real
  deterministic factor tool on 40/80-bit semiprimes (Pollard-rho; v2 used
  generator-emitted factors, accounting only). Target =
  `copied p q | p+q`. Digit-level tokens for numbers. Anti-shortcut pairs:
  same n, tool output withheld or swapped to a different n's factors
  (checker p*q==n rejects; training targets only from verified factors).
- Budget: 1200 steps from Stage 2 checkpoint; RAW control trained once at
  this stage only (endpoint necessity measurement, not every stage).
- Gate: TOOL sum exact >=0.90 overall, >=0.85 per bit-length; factor-copy
  exact >=0.97; copied factors satisfy p*q==n on >=99% of items where the
  copy segment is exact (sanity identity); TOOL-RAW gap >=0.85.
- Fail action: copy failure -> Stage 0 numeric-copy replay; sum failure
  with correct copies -> separate digit-addition micro-stage. Neither
  failure licenses blaming or removing the tool.

### Stage 4: learn to ASK (ReAct, one-token thought)

- Data: raw input only. Target sequence: `ACT <tool>` (LSB / FACTOR /
  NONE), then harness observation (shrunk, SEP-adjacent), then COPY |
  ANSWER as in Stages 1-3. `ACT NONE` controls: tasks whose answer is
  visible in the raw input (e.g. plaintext sentence completion, ROT with
  params in the prompt); tool output withheld and correct answer required
  without it. Teacher paths only (ToolLLM lesson); no search, no prose.
- Budget: 800 steps.
- Gate: tool-choice accuracy >=0.95; precision on `ACT NONE` >=0.90
  (always-call cannot pass); end-to-end exact >=0.85 and within 5 points of
  the always-provided TOOL condition from Stages 1-3; answer-without-ACT
  rate 0 by harness construction (observation withheld).
- Fail action: choice errors with intact copy/answer -> more ACT contrast
  pairs (same raw, tool-needed vs tool-free variants), not more copy data.
  This separation is the diagnostic v1 could not make.

### Stage 5: distractor and candidate robustness (Gorilla jitter)

- Data: candidate among 2-5 labelled candidates at random positions;
  0-70 distractor tokens (strings/hex reintroduced here, and only here);
  10% empty or wrong-candidate observations (target follows the selected
  candidate; selecting the right candidate is the trained behaviour).
- Budget: 800 steps.
- Gate: exact >=0.85 absolute and drop <=5 points vs Stage 4 at the largest
  offset/candidate count.
- Fail action: accept the retriever as part of the tool. Deploy Stage 4's
  top-1 SEP-adjacent format and record the jitter result as a negative
  result; do not spend the backbone learning search that the tool owns.

### Stage 6: full chain end-to-end

- Data: RAW PNG -> `ACT LSB` -> header observation -> copied header ->
  ciphertext decrypt -> flag = last plaintext word. 70% chain, 30% replay
  of Stages 1-3. Self-generated headers throughout (no oracle at train or
  test time in the chain condition).
- Budget: 1200 steps.
- Gate: flag exact >=0.80 (stretch; original gate 0.50), per-stage
  in-chain exact >=0.85 each, oracle-header ablation within 10 points of
  the self-header condition (compounding bounded and measured), RAW chain
  control 0.000 expected.
- Fail action: stages pass but chain fails -> interface/compounding
  problem: add Stage 2b-style self-conditioning for the S1->S2 boundary and
  retrain Stage 6 only. Do not retrain passed stages.

## 5. Measurement stack (reported at every gate, gates on exact)

1. Exact match by cipher / bit-length / output length / candidate offset.
2. Per-token accuracy; copy-segment exact; answer exact given copy correct;
   answer exact given copy wrong. (Locates copy vs transform vs arithmetic.)
3. Counterfactual swap accuracy (Stages 2-4): does the answer follow the
   tool output when only the tool output changes?
4. Tool-choice precision/recall including `ACT NONE` (Stage 4 onward).
5. Train vs held-out gap (v1: train token accuracy approximately equal to
   test, no generalisation gap; v2: train loss ~0 at exact 0.813): report
   both, never loss alone.
6. Unseen-token/combination rate per split (v1 reported 0.000 unseen tokens;
   keep that invariant or report deviations, since an enlarged XOR/key pool
   in Stage 1 changes what "generalisation" means).
7. Optional diagnostic, not a gate: a copy-probe (induction-style
   [A][B]...[A] items) tracked per checkpoint to date the phase change and
   test the Olsson prediction that probe accuracy jumps before exact match.

Kill rules, applied mechanically: improvement <3 points over 1200 steps at
a stage means change representation or interface, not steps. The same locus
(copy) failing two stages in a row stops all downstream spend. A stage gate
is never waived because a later stage "might still work": v2's STOP at S1
0.813 < 0.90, with S2/S3/CHAIN untrained, is the protocol this spec keeps.

## 6. First decisive experiment (spend order)

Run Stage 0 (600 steps) then Stage 1 arm A (nibbles, 1200 steps). Compare
against the v2 curve (0.180/0.780/0.813 at 600/1200/2400, XOR 0.604) at equal
steps. Predictions, stated so they can lose:

- Stage 0 copy passes (>=0.97 at length <=48) within 600 steps. If not, the
  curriculum theory is wrong at the circuit level and Stages 1-6 are moot.
- Stage 1 XOR exact rises >=15 points over 0.604 from nibbles alone. If not,
  byte representation is not the binding cause; go to the copy-head branch
  and drop the nibble claim.
- Stage 1 overall reaches >=0.90 by 1200 steps (v2 needed 2400 for 0.813).
  If warmup only shifts the curve left without lifting the plateau, the
  ceiling is capacity/data-pool, and the next lever is the queried XOR pool
  size (v2's own next lever), not more stages.

Only after Stage 1 passes does Stage 2 spend begin. RAW controls are run at
Stages 1, 3 and 6 endpoints only: the RAW=TOOL=0.000 gap in v1 was
informative exactly once, as a necessity control, and repeating it per
stage buys no information.

## 7. Risks and falsifiers

- Copy segment doubles effective output length; exact-match slip risk
  rises even as copy supervision improves. Mitigation: copy exactness is
  itself gated at Stage 0/1 before any transform depends on it.
- Nibbles double XOR target length (~48 bytes to ~96 tokens): per-token
  accuracy may rise while exact match falls. Both metrics are gated; exact
  decides.
- Counterfactual swapping could teach header-parroting without ciphertext
  use. The Stage 2a gate includes plaintext exact under the true header,
  so parroting alone cannot pass.
- `ACT NONE` controls may be too easy (visible-answer tasks unlike LSB
  tasks), letting always-call behaviour pass Stage 4 via the LSB arm while
  precision is measured on trivial controls. Controls must include
  near-miss tool-free variants of the same stages (params-in-prompt ROT,
  pre-factored sum).
- If Stage 0 passes and Stage 1 XOR still fails after nibbles and a copy
  head, the binding constraint is backbone capacity (d160) for byte
  sequences, and the correct conclusion is a wider embedding for byte
  tokens or a larger queried pool, stated as such rather than absorbed
  into more curriculum stages.

## 8. One-page summary

| stage | new skill | budget | gate (held-out exact) | fail action |
|---|---|---|---|---|
| 0 copy warmup | induction/copy | 600 | >=0.97 len<=48 | stop; fix representation |
| 1 S1 header | copy shrunk LSB output | 1200 | >=0.90, XOR>=0.85 | nibble -> copy head |
| 2a S2 oracle | apply params | 1200 | >=0.90, swap>=0.90 | transform micro-stage |
| 2b S2 self | tolerate own errors | 1200 | >=0.85, drop<=5pt | repair interface |
| 3 S3 factor | copy factors, add | 1200 | >=0.90, TOOL-RAW>=0.85 | numeric copy / add stage |
| 4 ACT | decide tool necessity | 800 | choice>=0.95, e2e>=0.85 | ACT contrast pairs |
| 5 jitter | distractor robustness | 800 | >=0.85, drop<=5pt | retriever owns search |
| 6 chain | end-to-end flag | 1200 | >=0.80 flag | self-conditioning, stage 6 only |

## References

- Yao et al., ReAct: Synergizing Reasoning and Acting in Language Models,
  ICLR 2023. arXiv:2210.03629.
- Patil et al., Gorilla: Large Language Model Connected with Massive APIs,
  2023. arXiv:2305.15334.
- Qin et al., ToolLLM: Facilitating Large Language Models to Master 16000+
  Real-World APIs, 2023. arXiv:2307.16789.
- Olsson et al., In-context Learning and Induction Heads, Anthropic, 2022.
  arXiv:2209.11895.
- Internal: train/research/CICADA-GAMES.md (v1 postmortem and v2 shrink /
  stage-wise results, gates, and STOP protocol quoted above).

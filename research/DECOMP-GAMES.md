# DECOMP-GAMES — decompilation games over self-generated binaries

Verdict: infrastructure works end-to-end (generation, stripped-disassembly
prompts, execution checkers, baselines, two transformer arms). **All three
gates FAIL.** The trained arms do not beat the mandatory baselines on any
level. Numbers below are from `runs/decomp_proto/results.json` (test =
75 unseen binaries/level).

## Toolchain (verbatim, checked before generation)

```
gcc (GCC) 16.2.1 20261122 | path=/usr/bin/gcc
GNU objdump (GNU Binutils) 2.47 | path=/usr/bin/objdump
GNU readelf (GNU Binutils) 2.47 | path=/usr/bin/readelf
```

## Task design

One C program per row, compiled locally (`gcc -O0|-O2`), stripped after
extracting the `<main>` address range from the unstripped objdump; the model
input is the `<main>` disassembly of the **stripped** binary (mnemonic +
operands, addresses/comments removed, callee names kept for direct calls).
Binaries are deleted after their sha256 is recorded; sources regenerate
deterministically from stored params, which is how the L2 checker recompiles
and runs the binary at eval time.

- **L1 behaviour**: `main` computes f(x) (5 families: affine, quadratic,
  branchy ternary, xor-mix, shift-mix; small randomized constants). Prompt =
  disassembly + fixed query quartet `[-3, 2, 5, 9]`; answer = f(x) values,
  ground truth obtained by running the binary (also cross-checked against
  the generator formula on off-quartet inputs: 500/500).
- **L2 key recovery**: `y = (((key ^ a) + b) * m) ^ c` (m odd ⇒ unique key)
  compared against embedded target T. Checker recompiles from params and
  runs the binary with the proposed key (secret sanity 75/75 pass, wrong
  key 0/500 pass at generation).
- **L3 constants quiz**: answer = all `$`-immediates of `<main>` in
  first-appearance order (nonzero, sign-extended 32-bit) + conditional-branch
  count. Checker compares constant sets (F1) and branch count exactly.

Obfuscation dials (random per binary, all levels): `none` plain literals;
`xor` each literal v emitted as `(v^K) ^ ka` with `volatile int ka=K`
(folded immediate in the binary, compiler cannot fold the volatile load);
`dead` opaque `if ((x ^ dc1) == dc2) y += dc3;` whose only integer solution
is x=100003, outside all query/key ranges, kept by -O2 because it is
runtime-dependent. Opt level -O0/-O2 random.

Tokenizer: jump targets and rip-relative displacements → ADDR; hex
immediates → decimal (signed-32 wrap); numbers |v|≤999 are single tokens
`n{v}`, larger values (L2 targets, dead sentinels) digit-expanded with sign
token `m`. Answers are always digit-expanded numbers separated by `,`
(L3 appends `;` + branch count).

Caps: 220 `<main>` lines, 700 disassembly tokens, 768 prompt tokens.
Observed max: 48 lines, 246 tokens. **Overflow: 0/1500 (0.0%).**

## Data

1500 binaries (500/level), 40.5 s generation wall (4 gcc workers).
Splits disjoint by binary seed/index: 350 train / 75 val / 75 test per level.
Dial×opt roughly uniform (6 cells/level, 70–93 binaries each).

## Models and baselines

One causal transformer per arm (d=96, 4 layers, 4 heads, ff=256, vocab 611,
~0.57M params + embeddings), CE on answer tokens only (incl. EOS),
AdamW lr 1e-3 cosine, batch 32 length-bucketed, ≤4 CPU threads.
Arm A (L1+L3, L3 upsampled ×4; L1 augmented with 8 extra random query
quartets per train binary answered by the verified formula): 700 steps,
949.7 s, final loss 1.77. Arm B (L2): 350 steps, 422.1 s, final loss 1.73.
Both undertrained (spec allowed ≤1500 steps/arm; wall under competing load
1-min 20–35 forced the cut). Teacher-forced answer-token accuracy on train
prompts: A 36%, B 51% — the models had not learned the tasks even in-sample.

Baselines: constant predictor = per-position mode (L1), modal key (L2),
modal constant-set (L3); nearest neighbour = train binary with max Jaccard
overlap of disassembly token sets, copying its answer (L2 verified by the
binary checker).

| Level | metric | model | mode | NN | gate | verdict |
|---|---|---|---|---|---|---|
| L1 | exact-match rate (all 4 outputs) | 0.000 | 0.000 | 0.013 | ≥0.50 and >base+0.10 | **FAIL** |
| L2 | checker pass, dial=none (n=24) | 0.000 | 0.000 | 0.042* | ≥0.30 | **FAIL** |
| L2 | checker pass, overall (n=75) | 0.027 | 0.000 | 0.027 | — | — |
| L3 | constant-set F1 (micro) | 0.523 | 0.613 | 0.686 | ≥0.80 | **FAIL** |
| L3 | branch-count exact | 0.587 | 0.653 | 0.907 | — | — |

*NN per-dial L2 pass rates were not recorded separately; overall NN = 0.027.
L2 model per-dial: none 0/24, xor 0/21, dead 2/30.

L3 is the only level with partial signal: most immediates are boilerplate
shared across binaries (hence mode F1 0.61), and the model reached 0.52 —
below simply copying the majority set. NN branch-exact 0.91 shows branch
count is largely determined by family/opt boilerplate.

Bug found and fixed during evaluation: the first greedy decoder used
left-padded batches, which poisoned pad positions through the encoder
layers (generated tokens were `<pad>`; teacher forcing exposed it at
36–51% token accuracy). Decode was changed to right-padded batches
matching training layout and checkpoints were re-evaluated without
retraining (`eval` subcommand); all numbers above are from the fixed decode.

## Binding constraint and next lever

Binding constraint: CPU wall under external load (1-min loadavg 19.6 at
train launch, 25–35 during training; step time drifted 0.47→1.4 s), so arms
stopped at 700/350 steps with loss plateaued ≈1.7. Deeper issue: predicting
numeric outputs/keys forces arithmetic (including modular inversion for L2)
into the weights from disassembly tokens — a hard, sample-hungry mapping
for a 0.6M transformer on 350 train binaries/level.

Next lever (recovered-C level, design): instead of numeric answers, the
model outputs C source for the computation (token-copying of structure and
constants, no arithmetic in weights). Checker: place recovered code in a
fixed harness (no I/O, token blacklist for `system|fopen|exec`, compile
timeout 5 s), compile with the same flags, run original and recovered
binaries on held-out inputs, pass iff outputs match on all probes
(behavioural equivalence, not text match; dead/xor dials are then free —
recovered code only needs to behave identically). This turns L1/L2 into a
copy/transpile task the same backbone can plausibly learn, and the binary
checker stays exact. Secondary: train longer on a quiet machine
(≥1500 steps/arm) and add a val-based early stop.

## Reproduction

```
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python tools/decomp_proto.py gen
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python tools/decomp_proto.py baselines
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python tools/decomp_proto.py train-eval --steps-a 700 --steps-b 350
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python tools/decomp_proto.py eval   # re-evaluate checkpoints only
```

`train-eval` refuses to train at 1-min load ≥40 and writes a NOT RUN
payload with the queue command (`--steps-a 1200 --steps-b 700`) instead.
Artifacts: `runs/decomp_proto/` (dataset.jsonl, summary_gen.json,
baselines.json, vocab.json, model_a.pt, model_b.pt, train_meta.json,
results.json). No `src/` edits, no commits, no network.

## L4 — recovered-C level (appended)

Spec: model emits exactly one function `int f(int x) { ... }` (no
`#include`, no `main`; signature is the whole contract). Checker compiles
the emitted source with `gcc -O0 -std=c11 -fno-builtin` (10 s/binary,
blacklist: include/main/system/popen/fopen/exec/fork/socket), links a
harness declaring `int f(int)`, and compares candidate outputs against the
recompiled original binary on 32 held-out inputs in [-50, 50] seeded per
binary; behaviour-match = all 32 equal, run timeout 5 s. Output cap 96
tokens (observed gold max 37); hitting the cap without EOS counts as
overflow = compile-fail. Data reused from v1 L1 rows, dials none+xor:
train 247 binaries (125 at -O0), test slices O0-none 12, O0-xor 12,
O2-none 16, O2-xor 13 (unseen seeds). Arm: same transformer backbone as
Arm A (d=96, vocab 311), target = canonical C with true literals;
1000 steps (guarded `l4` command, load1 35.43 at launch), 1659.9 s,
final loss 0.0585. Baselines: NN-copy (nearest train binary by disassembly
token Jaccard, emit its canonical C), stub `return 0;`, and gold canonical
C as checker sanity (compile 1.000, behaviour 1.000 on every slice).

| slice | model compile | model behaviour | NN behaviour | stub behaviour | overflow |
|---|---|---|---|---|---|
| O0 none (n=12) | 0.667 | 0.000 | 0.000 | 0.000 | 0.000 |
| O0 xor (n=12) | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| O0 primary (n=24) | 0.833 | 0.000 | 0.000 | 0.000 | 0.000 |
| O2 none (n=16) | 0.875 | 0.0625 | 0.0625 | 0.000 | 0.000 |
| O2 xor (n=13) | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |

Gates: compile ≥0.90 FAIL (0.833); behaviour ≥0.50 on none and >NN+10pts
FAIL (0.000 vs NN 0.000); xor ≥0.30 FAIL (0.000). Teacher-forced C-token
accuracy on train = 0.988: the arm memorized the 247 train binaries
(~128 epochs) instead of learning to copy constants from unseen
disassembly. Failure examples (O0, compile-ok but wrong behaviour):
fam1 gold `(-2)*x*x+4*x+(-11)` → emitted `(-2)*x*x+(-18)*x+1`
(structure right, two constants wrong); fam3 gold `((x^9)*(-3)+(-16))^(-14)`
→ emitted `((x^8)*(-3)+(-7))^18` (near-miss constants); fam0 gold
`3*x+7` → emitted `3*x+6` (off by one). Fam2 ternary rows garble
(e.g. `(x^7)*x+(*x+(-8);`) and account for most compile failures on
O0-none. Binding constraint is therefore constant recovery/generalization
from unseen immediates (and ternary structure), not C syntax in general:
templates are learned, the numbers are not copied. Next levers, in order:
(1) scale generated L1 binaries 10× (generation is cheap: 1500 in 41 s)
with fewer epochs, so copying must generalize; (2) iterative repair loop —
feed compiler errors/back a behaviour-mismatch x back as observation and
let the model revise; (3) -O2/branchy-dial slices only after (1).
Artifacts: `runs/decomp_proto/results_l4.json`, `model_l4.pt`,
`vocab_l4.json`; code in `tools/decomp_proto.py` (`l4` subcommand,
`--steps-l4 1000`, load-guarded with NOT RUN queue payload).

## L5 — scale-data decisive test for the constant-copy binding

Design (as specified): same generator families/dials and the L4 checker
verbatim (`int f(int x)`, cap 96 tokens, `gcc -O0 -std=c11 -fno-builtin`,
32 held-out inputs in [-50, 50]). A fresh pool of 15000 L1 binaries was
generated at seed offset 500000 (formula-verified 15000/15000, wall
729.3 s on the first attempt; that attempt then hit the load guard at
train launch — load1 46.43 ≥ 40 — and wrote a NOT RUN payload. The pool
was reused on relaunch). Train selection at 10× the L4 cells:
xor/O0 650, xor/O2 640, none/O0 600, none/O2 580 = 2470 binaries
(1250 at -O0). Test slices are the unchanged L4 held-out rows
(O0-none 12, O0-xor 12, O2-none 16, O2-xor 13). Training: same backbone
and batch 32 as L4, steps cap 1500 with a stated 1500 s wall cap;
relaunched at load1 35.93 (launch and train-launch), stopped by the wall
cap at step 1487 (1500.0 s, final loss 0.3502, ≈19 epochs — vs L4's
≈128 epochs over 247 binaries). Teacher-forced C-token accuracy on the
first 256 train examples: 0.886.

| slice | L5 model compile/behaviour | L4 model compile/behaviour | L5 NN-copy behaviour |
|---|---|---|---|
| O0 none (12) | 0.917 / 0.000 | 0.667 / 0.000 | 0.167 |
| O0 xor (12) | 1.000 / 0.000 | 1.000 / 0.000 | 0.000 |
| O0 primary (24) | 0.958 / 0.000 | 0.833 / 0.000 | 0.083 |
| O2 none (16) | 0.938 / 0.000 | 0.875 / 0.0625 | 0.0625 |
| O2 xor (13) | 1.000 / 0.000 | 1.000 / 0.000 | 0.077 |

Gates (unchanged from L4): compile ≥0.90 primary — **PASS** (0.958);
behaviour ≥0.50 on none and > NN+10pts — **FAIL** (0.000 vs NN 0.167);
xor ≥0.30 — **FAIL** (0.000). Overflow 0.000 everywhere; gold checker
sanity 1.000/1.000. Constant-copy probe on O0-none (integer literals
regex-extracted from emitted C vs gold canonical C): exact-sequence
rate 0.000, mean per-position accuracy 0.236. Examples: gold
`[-2, 4, -11]` → emitted `[-2, -5, -2]`; gold `[9, -3, -16, -14]` →
emitted `[17, -3, -6, -16]`. First/salient constants are sometimes
copied; slot-wise identification of the remaining immediates is not.

Conditional repair (triggered: compile ≥0.90 and behaviour 0.000 ≤ NN):
one fine-tune of 300 steps (225.4 s, wall cap 600 s) from the L5
checkpoint on 256 sampled train rows, prompt augmented with a
checker-diagnostic suffix (status code + first-mismatch x/golden/
candidate; no gold constants — design in the `l5` code comments).
Result (L5-repair): behaviour 0.000 on every slice and compile
*worsened* (primary 0.792, O2-none 0.500; TF on its train subsample
0.937). All repair gates FAIL. The diagnostic context did not teach
revision in 300 steps over 256 examples.

Updated binding: ×10 data fixed the syntax/compile problem (0.833 →
0.958 primary compile; templates now generalize) but exact constant
recovery stayed at 0.000 with only 0.236 immediate-position accuracy.
The binding is now purely semantic slot-identification of immediates in
unseen disassembly — not data scale at 2470 binaries, and not syntax.
NN-copy reaching 0.167 on O0-none also shows a bigger pool helps
nearest-neighbour matching more than it helps the transformer.
Next levers: (1) copy-focused supervision/auxiliary immediate-pointer
head or constrained decoding that must copy `$`-immediates from the
prompt in order; (2) more epochs at this scale on a quiet machine
(loss was still plateauing ≈0.35–0.50 at the wall cap); (3) repair with
orders of magnitude more diagnostic examples, not 256.
Artifacts: `runs/decomp_proto/dataset_l5_pool.jsonl` (+ summary),
`vocab_l5.json`, `model_l5.pt`, `model_l5_repair.pt`, `results_l5.json`;
code: `l5` subcommand in `tools/decomp_proto.py` (load guard writes
NOT RUN with queue `l5 --steps-l5 1500`).

## L6 — pointer/copy decoding (appended with L7; actuals from results_l6.json)

Mechanism: PointerLM adds ptr_q/ptr_k over normed hidden states; pointer
scores over prompt immediate positions (n{v} tokens) with CE loss at
aligned gold-literal positions (greedy earliest-unmatched equal-value
alignment from generator records; coverage 3701/8372 = 0.4421). At
inference, LM literal proposals are replaced by the pointer argmax's
prompt token (202/202 literal steps substituted). Same L5 data/splits,
checker and gates as L5. Result: wall-capped at step 646/1500
(1501.5 s, load spiked to ~49 during training; final loss 1.4441,
TF train 0.847). Primary-O0 compile 0.542 (FAIL <0.90), behaviour 0.000
on O0 slices (O2-none 0.0625), probe exact 0.000 / position-acc 0.183
(worse than L5's 0.236). Pointer substitution at this training level
degraded even syntax: slot identity could not be learned in 646 steps.
Note: figures quoted in the L7 task prompt for L6 (1487 steps, compile
0.833, posacc 0.500) do not match `results_l6.json`; the numbers above
are the file's.

## L7 — pointer arm + constrained decoding + longer training

Changes vs L6 (both stated): (1) constrained decoding — pointer picks
are restricted to unconsumed prompt-immediate occurrences (each n{v}
occurrence in the tokenized disassembly consumable once; the multiset is
exactly the prompt's immediate occurrences from the generator records);
a violation is counted when the unconstrained pointer argmax would
re-emit a consumed occurrence. (2) 4500 steps requested under an 1800 s
wall cap (same L6 data/splits/arm otherwise). Launched at load1 31.25
(launch and train-launch); wall cap stopped training at step 1936
(1800.7 s, final loss 0.9044, ≈25 epochs; TF train 0.8813).

| slice | L7 model compile/behaviour | L6 actual compile/behaviour | L5 compile/behaviour | NN-copy behaviour |
|---|---|---|---|---|
| O0 none (12) | 0.667 / 0.000 | 0.417 / 0.000 | 0.917 / 0.000 | 0.167 |
| O0 xor (12) | 1.000 / 0.000 | 0.667 / 0.000 | 1.000 / 0.000 | 0.000 |
| O0 primary (24) | 0.833 / 0.000 | 0.542 / 0.000 | 0.958 / 0.000 | 0.083 |
| O2 none (16) | 0.125 / 0.125 | 0.500 / 0.0625 | 0.938 / 0.000 | 0.0625 |
| O2 xor (13) | 0.385 / 0.000 | 0.692 / 0.000 | 1.000 / 0.000 | 0.077 |

Gates: compile ≥0.90 primary-O0 **FAIL** (0.833); behaviour >NN+10pts on
none **FAIL** (0.000 vs NN 0.167); behaviour >NN on xor **FAIL**
(0.000 vs 0.000, not strict). Constraint: 56 violations / 170 literal
steps = 0.3294 would-be out-of-multiset picks, 0 fallbacks — the
constraint was active on a third of literal steps but did not fix slot
order. Constant-copy probe on O0-none: exact-sequence 0.000 (unchanged),
mean position accuracy 0.2444 (L6 actual 0.1833, L5 0.2361; the
0.500 quoted in the L7 prompt does not match either results file).
Examples: gold `[-2, 4, -11]` → emitted `[-4, -20, -8]`; gold
`[7, -4, -11, -14, -3]` → emitted `[-4, -20, 3, 6]` (values are prompt
immediates, wrong slots). Split verdict: on O0-xor syntax is solved
(compile 1.000) and behaviour is pure slot-identity failure; on O0-none
both fail (compile 0.667 — template garbling, as L4 fam2); on O2 the
pointer+constraint arm's compile collapses (0.125/0.385) while the two
compiling O2-none cases happen to match behaviour. Binding has shifted
from L5's "copy the values" to "assign the right occurrence to the right
slot" — pointer attention over raw disassembly positions does not
identify slots, and longer pointer training (1936 vs 646 steps) mainly
degraded -O2 syntax. Next lever: slot-supervised copy (auxiliary
classification of immediate roles from the generator's AST, or
decode-time search over assignments scored by recompiled behaviour
against the original binary on probe inputs — checker-in-the-loop
beam search, which needs no gold at inference).
Artifacts: `runs/decomp_proto/results_l7.json`, `model_l7.pt`,
`vocab_l7.json` (31 MB total under runs/decomp_proto/, disk 61G free);
code: `l7` subcommand in `tools/decomp_proto.py`.

## L8 — eval-only beam search over literal assignments

No training. Beam width 8 over literal-slot immediate assignments from
the L7 pointer probabilities, with the L7 per-occurrence multiset
constraint: template steps are deterministic LM argmax shared by all
beams; at a literal step each beam expands over the top-8 pointer-ranked
unconsumed prompt-immediate occurrences (score += pointer log-prob,
template steps += LM log-prob), pruned to 8 beams. Distinct candidates
(mean 7.1–7.4/binary) are scored with the existing checker on the L7
slices; oracle@8 = any candidate passes. First attempt crashed on a
full shared `/tmp` (gcc temporaries); fixed by pointing TMPDIR at
`runs/decomp_proto/tmp_l8` inside `do_l8` (no foreign files touched).
Load at launch 40.05, wall 81.8 s (cap 1500 s, not hit), 4 threads.

| slice | greedy-L7 compile/beh | beam top-1 compile/beh | oracle@8 compile/beh | NN-copy beh |
|---|---|---|---|---|
| O0 none (12) | 0.667 / 0.000 | 0.583 / 0.000 | 0.750 / 0.000 | 0.167 |
| O0 xor (12) | 1.000 / 0.000 | 0.917 / 0.000 | 1.000 / 0.000 | 0.000 |
| O0 primary (24) | 0.833 / 0.000 | 0.750 / 0.000 | 0.875 / 0.000 | 0.083 |
| O2 none (16) | 0.125 / 0.125 | 0.188 / 0.125 | 0.375 / 0.125 | 0.0625 |
| O2 xor (13) | 0.385 / 0.000 | 0.462 / 0.000 | 0.692 / 0.000 | 0.077 |

Gates: compile ≥0.90 primary-O0 **FAIL** (beam 0.750; even oracle@8
0.875 < 0.90); behaviour >NN+10pts **FAIL** (0.000 vs NN 0.167 on none);
xor >NN **FAIL** (0.000 = 0.000). Beam search does not beat greedy-L7
on behaviour anywhere (identical 0.000 on O0; the only passes are the
same 2 O2-none rows greedy already passes) and slightly worsens
top-1 compile (0.833 → 0.750). Oracle@8 behaviour is also 0.000 on all
O0 rows: no beam candidate contains a correct assignment, because the
shared template skeleton itself is wrong on those rows (e.g. fam1
emitted as `x*x*x+...`) and correct constants fall outside the top-8
pointer choices. Search over assignments cannot fix a wrong skeleton
or a pointer distribution that never ranks the right occurrence first.
Binding remains slot assignment under a correct template; next lever
is checker-in-the-loop search over templates as well as constants
(beam over LM top-k at every step, scored by partial behaviour probes),
or slot-supervised training. Artifacts: `runs/decomp_proto/results_l8.json`;
code: `l8` subcommand in `tools/decomp_proto.py`.

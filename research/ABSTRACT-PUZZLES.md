# Abstract reasoning puzzles: rule induction vs memorization (prototype)

Question: does a small transformer trained on some programmatic rule families
generalize to held-out rule families, and does a rule transfer across dimensions?

## Tokenization (exact, shared by all arms)

Vocab 53 tokens: `PAD BOS SEP EOS NL LAYER AXZ AXY AXX COLON COMMA S E Q M DR
R2 R3 R4 C0..C9 N0..N7 P0..P15` (colors/digits are `C<digit>`).

- Plain: `BOS <input> SEP <output> EOS`, next-token loss on the whole sequence.
- Scratchpad (input-echo, not an oracle trace): `BOS <input> SEP <input> SEP <output> EOS`.
- 2D grids: row-major `C` tokens, `NL` between rows. 1D: bare `C` tokens.
- 3D (token stack): `AX<axis>` then per z-layer `LAYER <rows>`, rows along y,
  columns along x, e.g. `AXZ LAYER C0 C3 C0 NL ... LAYER ...`.
- Graph: adjacency per node `Ni COLON N<j> COMMA ...`, `NL` between nodes;
  output is one `C<distance>` per node in node order.
- Family markers live in the input: `S..E` segment brackets, `Q` masked term,
  `R<k>` repeat count, `M` marker cell, `P<t>` goal index, `DR` move-right.

## Families (deterministic generators, seeded; grids ≤6×6 here, 3D 3×3×3, 1D ≤13)

Train (7): a `revseg` reverse bracketed 1D segment; b `ap` arithmetic-progression
completion (`Q` masks); c `copycount` repeat bracketed pattern k times;
e `grav2d` per-column gravity down; f `holes` fill ring interior with `C8`;
j `grav3d` gravity along z across layers; l `bfs` node color = BFS distance from node 0.
Held-out (5, never trained): d `movemarker` swap marker cell to `P<t>` position;
g `moveobj` move object right until obstacle/wall; h `symmetry` mirror left half to right;
i `sizerank` recolor objects largest→C1, mid→C2, smallest→C3; k `slicesym` mirror x=0 plane to x=2.
Dimension-transfer pairs (explicit): gravity 2D `e` → 3D-z `j` (in-train analogue) and
→ 3D-y `t_grav3d_y` (held-out axis variant, token format `AXY ...`, falls along y);
mirror 1D `a` → 2D `t_mirror2d` (flip every row left-right, no brackets).
Payment: exact-match on output token sequence; cell accuracy = matching tokens / max(len).

## Protocol (REDUCED, honest)

Spec asked ~200k examples / enough steps for gates; CPU contention from sibling
agents (load average 66–103 on 20 cores; a step cost ~9s vs 0.35s unloaded) forced:
120 steps/arm, batch 32, 1000 train examples/family in pool (7000/arm, 3840 seen),
30 eval/family, lr 6e-4, d256 4L 8-head tied embeddings, 3,238,656 params both arms
(matched exactly), length-bucketed batches, KV-cache greedy decoding (verified
token-identical to full-forward greedy). Final train loss plain 3.51 / scratch 3.15
(still falling): both arms are severely undertrained. 2 earlier attempts were killed
at 400–1300 steps for wall; only the completed 120-step run is reported.

## Results (exact / cell, n=30 per family)

| split | plain | scratch(echo) | copy baseline | mode baseline |
|---|---|---|---|---|
| seen (7 fam) | 0.010 / 0.282 | 0.048 / 0.349 | 0.000 / 0.524 | 0.000 / 0.362 |
| held-out (5 fam) | 0.000 / 0.294 | 0.000 / 0.330 | 0.000 / 0.713 | 0.000 / 0.444 |
| transfer (2 fam) | 0.000 / 0.472 | 0.000 / 0.477 | 0.017 / 0.670 | 0.000 / 0.535 |

Per family exact (plain / scratch): seen — revseg 0/0, ap 0.067/0.333, copycount 0/0,
grav2d 0/0, holes 0/0, grav3d 0/0, bfs 0/0. Held-out — movemarker, moveobj, symmetry,
sizerank, slicesym all 0.000/0.000. Transfer — grav3d_y, mirror2d all 0.000/0.000.
Cell detail in `runs/abstract_puzzles/results.json`. Copy-baseline cell is high
(0.52–0.71) because background `C0` dominates; both models score *below* the copy
floor on cell, i.e. at 120 steps they have not reliably learned even to copy.

## Gate verdicts (pre-declared)

- Seen-family exact ≥ 0.70: FAIL (plain 0.010, scratch 0.048).
- Held-out exact ≥ 0.30 across ≥2 families: FAIL (0.000 all five, both arms).
- Transfer drop ≤40pts vs seen analogue: vacuous — exact ≈ 0 everywhere, so the drop
  is 0pts but there is no positive analogue performance to transfer from. No transfer claimed.
- Verdict: no rule induction demonstrated; held-out exact equals the copy/mode floor (0)
  per family, so by the pre-declared rule this is memorization-only territory, and even
  memorization of seen families is near-zero at this training scale. The one positive
  signal: input-echo scratchpad lifts `ap` exact 0.067→0.333 (cell 0.50→0.87).

## Binding constraint

Training scale under CPU contention (steps × wall), not tokenization or architecture:
loss was still falling at cutoff and cell accuracy is below the copy floor, the classic
undertrained signature. Tokenization is the secondary confound for the *cell* metric
only (C0 dominance inflates copy). Next lever, in order: (1) run unloaded or on GPU to
≥5k steps/arm, (2) then judge tokenization (e.g. run-length/object tokens) if exact stays ~0.

## Reproduce

```
cd /home/sehaxe/dormouse2/train
.venv/bin/python tools/abstract_puzzles_proto.py --steps 120 --per-family 1000 \
  --eval-per-family 30 --threads 8 --batch 32 --lr 6e-4
```
Device CPU only (8 threads cap honored in config; contention was external).
Completed-run wall 1951s (train 587s+402s, eval 615s+341s); total session wall incl.
killed attempts ≈ 2.5h. Artifacts: `runs/abstract_puzzles/{results.json,run.log,plain.pt,scratch.pt}` (25MB).
No `src/` edits, no commit.

## Rerun at 5000 steps/arm (2026-12-12, GPU)

Device acquisition: poll from 22:48 — GPU0 held 14.6GiB/93–100% throughout, GPU1 held
5021MiB/100% until poll 10 (22:53) when it dropped to 27MiB/0%; loadavg was 44–51.
Ran pinned `CUDA_VISIBLE_DEVICES=1` (RTX 5060 Ti), `--device cuda` (new flag; also
`--eval-at` mid-training evals added, threaded/collective paths unchanged otherwise).
Same data/tokenization/eval: batch 32, lr 6e-4 cosine over 5000, per-family pool 1000,
eval 30/family, seed 0 primary (`results5k.json`, wall 273s: train 125s+129s, eval 7s+7s)
and seed 1 (`results5k_seed1.json`, wall 275s; ran because wall/GPU window allowed).
`plain.pt`/`scratch.pt` now hold the seed-0 5000-step checkpoints (120-step ones replaced);
seed-1 copies kept as `*_seed1.pt`, seed-0 also as `*_seed0.pt`. Old `results.json` untouched.
Final losses: seed0 plain 0.518 / scratch 0.443; seed1 plain/scratch ≈0.47/0.43.

### Tables (exact / cell, n=30/family)

| seed/arm | seen | held-out | transfer | copy (seen/held/trans cell) |
|---|---|---|---|---|
| s0 plain | 0.624 / 0.878 | 0.000 / 0.486 | 0.000 / 0.598 | 0.524 / 0.713 / 0.670 |
| s0 scratch | 0.610 / 0.878 | 0.000 / 0.426 | 0.000 / 0.583 | (same baselines) |
| s1 plain | 0.652 / 0.918 | 0.000 / 0.385 | 0.000 / 0.373 | (same baselines) |
| s1 scratch | 0.571 / 0.877 | 0.000 / 0.402 | 0.000 / 0.513 | (same baselines) |

Per-family exact s0 plain/scratch, s1 plain/scratch: a_revseg 0/.0/.067/0,
b_ap 1/1/1/1, c_copycount .967/.900/.933/.867, e_grav2d .067/.067/.167/0,
f_holes .833/.833/.900/.867, j_grav3d .833/.867/.867/.767, l_bfs .667/.600/.633/.500;
all held-out (d,g,h,i,k) and both transfer families 0.000 in every arm/seed.

Learning curve (seen exact avg; held-out and transfer exact = 0.000 at every point):
s0 plain 500:.143 1000:.162 2000:.405 5000:.624; s0 scratch .052/.167/.371/.610;
s1 plain .086/.190/.495/.652; s1 scratch .010/.157/.429/.571.
(Note: mid-points sit on the 5000-step cosine schedule, so the curve is a within-run
trajectory, not separately-trained shorter runs.)

### Gate verdicts (unchanged gates)

- Seen exact ≥0.70: FAIL narrowly in all 4 runs (0.571–0.652), dragged by a_revseg
  (0–0.067, cell 0.36–0.44) and e_grav2d (0–0.167, cell 0.86–0.91 near-misses);
  the other five seen families reach 0.50–1.00.
- Held-out exact ≥0.30 across ≥2 families: FAIL absolutely — 0.000 for all 5 families
  × 2 arms × 2 seeds at 5000 steps, and 0.000 at steps 500/1000/2000 too, while seen
  exact climbed ~0.1→0.62 over the same trajectory. No rule-induction signal.
- Transfer drop ≤40pts: literal pass but vacuous — t_grav3d_y exact 0 vs e_grav2d
  0.067–0.167 analogue (drop ≤17pts), t_mirror2d 0 vs a_revseg 0–0.067. Exact 0 on the
  transfer side in all runs, so no positive transfer is claimed.

### Verdict

Memorization-only stands at 5000 steps: held-out exact is flat zero while seen families
learn, so the gap is not explained by the earlier undertraining. Seen-cell (0.88–0.92)
is well above the copy floor (0.524), so the models are not globally undertrained;
loss still falls mildly (~0.05/1000 steps near 5000) and the seen curve suggests
≥0.70 may arrive around 7–10k steps via the two lagging families, but nothing in the
curve predicts held-out movement. Binding constraint is now per-family, not scale:
a_revseg reversal alignment (cell barely above copy) and e_grav2d exact-match
brittleness (cell ≈0.9, exact ≈0.1). Input-echo scratchpad gives no advantage at
5000 steps (seen 0.610/0.571 vs plain 0.624/0.652; held-out 0 both arms) — drop it.

Next lever: train-side aids for the two lagging families only matters for the seen gate;
for induction, change the interface — e.g. object/segment tokens or a copy/induction-head
friendly layout — then retest held-out at 5000 steps on a free GPU (exact command below).

```
cd /home/sehaxe/dormouse2/train
CUDA_VISIBLE_DEVICES=1 .venv/bin/python tools/abstract_puzzles_proto.py --device cuda \
  --steps 5000 --batch 32 --per-family 1000 --eval-per-family 30 --threads 4 \
  --lr 6e-4 --seed 0 --eval-at 500,1000,2000,5000 \
  --out runs/abstract_puzzles/results5k.json
```

## Object-token interface rerun — NOT RUN (no GPU window, 2026-12-12)

Interface implemented in `tools/abstract_puzzles_proto.py` (`--interface obj`, default `cell`
unchanged for 1D/graph). For the 9 grid families (2D: grav2d, holes, moveobj, symmetry,
sizerank, mirror2d; 3D: grav3d-z, grav3d-y, slicesym) the cell-token sequence is replaced by
a deterministic parser encoding: optional prefix (`DR`/`AXZ|AXY|AXX`, retained) then per object
`OBJ C<color> I<size> I<origin...> I<bbox-size...> <per-cell deltas rel. bbox origin, sorted lex>`
then `BG I<count>`. Objects = 4-connected same-color (2D) / 6-connected same-color (3D) components,
background excluded (count only in `BG`); canonical object order = anchor cell lex, then color.
Renderer (code, not learned) reconstructs the grid with background as complement;
OVERLAP RULE: first object wins, later overlapping/out-of-bounds cells dropped, malformed headers
truncate. Eval exact/cell are computed on the rendered grid vs the true cell grid.
New vocab: `OBJ BG I0..I31` (87 total; old cellular checkpoints incompatible, cellular
`plain_seed0.pt`/`scratch_seed0.pt` copies from the 5k run are preserved). Max position raised
256→512 (longest object sequence observed 210 tokens; grav3d ≈207 total sequence vs 85 cellular).
Deviations from spec: none material — `DR`/axis prefixes kept as leading tokens; 2D deltas are
(dy,dx) pairs, 3D triples, as specified. 1D (revseg/ap/copycount/movemarker) and graph (bfs)
keep the previous tokenization exactly, so revseg is expected unchanged.

Parity (MUST-pass, PASSES): `--parity-check` round-trips parser→encoder→renderer on all
9 grid families × 200 seeds × (input+output) = 3600/3600 identity. (First run caught a
renderer off-by-one in header advance, 10/3600; fixed, now 3600/3600.) In-process smoke of
train+evaluate with `--interface obj` also passes (untrained model renders mostly-background
grids, cell ≈0.9 vs truth, expected).

Why NOT RUN: at start GPU1 was free (27MiB, 23:04) but the tenant returned during parity
(4161MiB by 23:05); a 10-minute poll (23:05–23:15, 20 checks) never saw either card <2GiB
(GPU0 14.6GiB, GPU1 4.2–5.0GiB, both ~100% util). CPU fallback refused: loadavg 25.6 at poll
start but 33.7 (>30) at decision time, and 5000 CPU steps on ~200-token sequences cannot fit
the wall cap. No tenant was killed. Hypothesis OPEN, not falsified: gates (held-out ≥0.30
across ≥2 families; seen ≥ cellular plain 0.624/0.652; transfer exact >0) are unevaluated
for the object interface. Cellular comparator per-family held-out exacts remain 0.000
(moveobj, symmetry, sizerank, slicesym) from the 5k rerun above.

Queue-ready command (run when a card shows <2GiB other usage; seed 0 first, seed 1 same
with `--seed 1 --out runs/abstract_puzzles/results_obj5k_seed1.json` if wall allows):

```
cd /home/sehaxe/dormouse2/train
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
CUDA_VISIBLE_DEVICES=1 .venv/bin/python tools/abstract_puzzles_proto.py --device cuda \
  --interface obj --arms plain --steps 5000 --batch 32 --per-family 1000 \
  --eval-per-family 30 --threads 4 --lr 6e-4 --seed 0 \
  --eval-at 500,1000,2000,5000 --out runs/abstract_puzzles/results_obj5k.json
```
(`--arms plain` only: scratchpad dropped. This overwrites `plain.pt` with the 87-token
object-interface checkpoint; cellular seed-0/1 copies are the `*_seed0.pt`/`*_seed1.pt` files.)

## Object-interface run (watcher protocol, 2026-12-12 23:16–23:27)

Window: poll started 23:16:28; poll 2 at 23:21:29 found GPU1 at 27MiB (GPU0 min over poll
14589MiB, GPU1 min 27MiB), so the queued seed-0 command ran verbatim on GPU1
(`CUDA_VISIBLE_DEVICES=1 ... --interface obj --arms plain --steps 5000 ... --seed 0
--out runs/abstract_puzzles/results_obj5k.json`). First launch crashed on a code bug before
training: `KeyError: 'I32'` at `tools/abstract_puzzles_proto.py:409` (`encode`) because the BG
count reaches 36 on 6×6 grids but integer tokens only went to I31; fixed at
`tools/abstract_puzzles_proto.py:27` to I0..I63 (vocab 119), parity re-verified 3600/3600,
relaunched immediately on the same window. Parity was re-verified PASS (3600/3600) before polling.
Seed 0 completed: wall 341.7s, final loss 0.605, params 3,321,088. Seed 1 NOT RUN: at 23:27:42
GPU1 already held 3459MiB by another tenant (no longer <2GiB), per protocol not re-polled.
`plain.pt` now holds this object-interface seed-0 checkpoint (119-token vocab).

### Results vs cellular comparator (seed0 plain: seen .624/.878, held 0/.486, trans 0/.598)

| split | object s0 exact/cell | cellular s0 plain exact/cell |
|---|---|---|
| seen | 0.443 / 0.823 | 0.624 / 0.878 |
| held-out | 0.000 / 0.579 | 0.000 / 0.486 |
| transfer | 0.000 / 0.713 | 0.000 / 0.598 |

Per-family exact (object s0 vs cellular s0 plain): a_revseg 0/.0 (1D interface unchanged, as
expected), b_ap 1/1, c_copycount .867/.967, e_grav2d 0/.067 (cell .810 vs .905),
f_holes .733/.833, j_grav3d 0/.833 (cell .805 vs .993 — catastrophic), l_bfs .500/.667.
Held-out exact, all zero: d_movemarker 0 (cell .307), g_moveobj 0 (cell .899 — near-miss),
h_symmetry 0 (cell .383), i_sizerank 0 (cell .649), k_slicesym 0 (cell .655).
Transfer exact, both zero: t_grav3d_y 0 (cell .796), t_mirror2d 0 (cell .630).
Curve (seen exact avg): 500:.124 1000:.152 2000:.229 5000:.443; held-out and transfer
exact 0.000 at every curve point.

### Gates and verdict

- Held-out ≥0.30 across ≥2 families: FAIL (0.000 for moveobj, symmetry, sizerank, slicesym,
  movemarker). Interface does NOT unlock induction.
- Seen ≥ cellular plain .624: FAIL (.443) — object interface actively hurts seen families,
  worst where components are singletons (grav3d: sparse voxels become ~8 one-cell objects,
  long sequences, origin arithmetic; exact .833→0).
- Transfer exact >0: FAIL (0 in both transfer families).
Verdict: still memorization-only, and the interface is not the binding constraint either.
Next suspect from the per-family pattern: output-order canonicalization — gravity/moveobj
change object anchors, so the model must re-sort objects into anchor order while also doing
coordinate arithmetic, under a parser that fragments sparse grids into singletons.
(moveobj cell .899/exact 0 and grav3d cell .805/exact 0 are the fingerprints.)
Next lever: keep the cellular interface and instead fix output ordering (emit objects/cells
in input order with updated coordinates) or drop object encoding for sparse grids; do not
scale steps on this interface.

## ORD variant: correspondence-order output (2026-12-12, GPU1)

Hypothesis tested: anchor-order output forces the model to RE-SORT objects after the
transformation (moved/fallen objects change anchor rank). ORD removes re-sorting.
Matching rule (exact): greedy nearest-anchor matching, no distance threshold; all
(input,output) object pairs sorted by (Manhattan anchor distance, output colour,
input colour, |size_out−size_in|, output anchor, input anchor), assigned greedily.
Output sequence = matched outputs in their input object's slot order (disappeared inputs
emit nothing), then unmatched (new) outputs appended in canonical anchor order.
Parser/renderer/vocab (OBJ/BG/I0–63) unchanged from `--interface obj`; 1D/graph unchanged.

Parity re-passed before training (obj round-trips 3600/3600 plus ORD output round-trips
1800/1800, zero failures). Flip-rate diagnostic (fraction of GT pairs, 200 seeds/family,
where ORD order ≠ anchor order): e_grav2d .765, f_holes .210, g_moveobj .000,
h_symmetry .960, i_sizerank .000, j_grav3d .860, k_slicesym .955, t_grav3d_y .575,
t_mirror2d .705. So the suspect was already dead for moveobj/sizerank (no re-sorting
exists there) but alive for grav2d/grav3d/symmetry/slicesym/mirror2d; training ran to
test those. Watcher: poll 23:29:01, every ~5min; window GPU1 27MiB at 23:44:02
(mins over poll: GPU0 14589MiB, GPU1 27MiB). Seed0 wall 326.0s (final loss 0.605),
seed1 wall 304.8s (0.564; GPU1 still free at seed0 end). `plain.pt` holds ORD seed1
(seed0 ORD checkpoint overwritten by the seed1 run; copy saved as `plain_ord_seed1.pt`).

### Results vs comparators (exact/cell)

| split | ORD s0 | ORD s1 | anchor-obj s0 | cellular s0 plain |
|---|---|---|---|---|
| seen | .476/.831 | .457/.848 | .443/.823 | .624/.878 |
| held-out | .000/.593 | .007/.585 | .000/.579 | .000/.486 |
| transfer | .000/.702 | .000/.702 | .000/.713 | .000/.598 |

Per-family exact ORD s0/s1: seen — revseg 0/.033, ap 1/1, copycount .833/.867,
grav2d .033/0, holes .833/.733, grav3d 0/0, bfs .633/.567. Held-out — movemarker 0/0,
moveobj 0/.033 (1/30, the only nonzero held-out cell in either seed), symmetry 0/0,
sizerank 0/0, slicesym 0/0 (cells .32–.92; moveobj cell .918/.903). Transfer 0/0 both.
Curve seen exact: s0 .114→.162→.300→.476; s1 .138→.181→.314→.457 (@500/1000/2000/5000);
held-out exact 0.000 at every point except s1@5000 (.007, the single moveobj hit).

### Gates and verdict

- Held-out ≥0.30 across ≥2 families AND > anchor-obj: FAIL (s0 avg .000; s1 avg .007 from
  one moveobj instance; no family ≥.30). Ordering was not binding.
- Seen ≥.443 (anchor-obj): PASS barely (.476/.457); seen ≥.624 (cellular): FAIL.
  ORD ≈ anchor-obj overall (+.03 seen), far below cellular.
- Transfer exact >0: FAIL (0 in both families, both seeds).
Verdict: ordering exonerated too. Removing re-sorting where flip rates reach .86–.96
(grav3d, symmetry, slicesym) changed nothing on held-out exact, and moveobj/sizerank had
no re-sorting to remove yet stayed at exact ≈0 with cell .40–.92. Last suspect (named, not
implemented here): coordinate/shape-delta emission precision under sparse singleton
fragmentation — models place approximately right objects (cell .8–.9) but miss exact
origins/deltas, plus per-family data scale (1000-example pools) for coordinate arithmetic.

## In-distribution control: can each held-out family be learned at all? (2026-12-13, GPU1)

Setup: cellular plain, single-family training via new `--train-families` flag
(`tools/abstract_puzzles_proto.py:607`, data loop `:637`), 5000 steps batch32 lr6e-4,
pool 1000 train instances of that family only (train seeds `1e6*seed0 + (100+fam_idx)*10000
+ i*17`, verified disjoint from the eval seeds `900000+fam_idx*100000+i*31`), eval 30
same-family unseen instances. GPU1 was already free at launch check (27MiB, 23:55:50) and
stayed free throughout; no poll wait was needed, no tenant killed. Walls 115–123s per run
(train ~107–114s + eval). Checkpoints saved per family as `ctrl_<fam>.pt`
(`plain.pt` overwritten each run, last = moveobj seed1).

| family | in-dist exact/cell @5000 | curve exact @500/1000/2000/5000 | held-out comparator (cellular multi 5k) | verdict per family |
|---|---|---|---|---|
| g_moveobj | 1.000 / 1.000 (s1 also 1.000/1.000) | .067/.733/.967/1.0 (s1 .033/.933/1/1) | 0.000 / cell .524* | CAN express/learn: held-out failure = generalization, emission exonerated |
| h_symmetry | 0.933 / 0.997 | 0/1.0/.833/.933 | 0.000 / .416 | CAN learn: generalization failure, emission exonerated |
| i_sizerank | 0.100 / 0.799 | 0/.033/.100/.100 (flat from 2000) | 0.000 / .521 | Emission precision binding: cell .80 but exact .10, curve flat — near-miss recolor/rank errors even in-distribution |
| k_slicesym | 1.000 / 1.000 | 1/1/1/1 (solved by step 500) | 0.000 / .628 | CAN learn trivially in-dist: held-out failure = generalization, emission exonerated |
| d_movemarker | 0.267 / 0.809 | 0/.067/.267/.267 (still rising slowly, loss .315 highest) | 0.000 / .341 | Emission precision binding (partial): swapping marker to `P<t>` position imprecise even in-dist; more steps/data may lift it, not zero-capacity |

*moveobj held-out cell comparator from cellular multi-family 5k run (g_moveobj cell .524);
in the multi-family run its ORD cell was .899–.918. All other held-out exacts 0.000 as before.

Interpretation (per family, no cross-family generalization): for moveobj, symmetry and
slicesym the cellular interface + emission CAN express the rule perfectly when trained on it,
so their held-out 0.000 in multi-family training is a generalization/induction failure,
not an interface or capacity failure — memorization-only verdict stands for those three,
now with emission exonerated. For sizerank and movemarker the model cannot even fit the
family in-distribution to exactness (exact .10/.267 at cell .80): emission precision
(exact coordinate/rank/swap placement) is binding there before any induction question.

## Emission-precision fixes: sizerank RANK head + movemarker pointer head (design, 2026-12-13, NOT RUN)

Scope: only `i_sizerank` and `d_movemarker`, cellular plain, proto only
(`tools/abstract_puzzles_proto.py`). Measured basis is the in-distribution
control above: sizerank exact .100 / cell .799, curve 0/.033/.100/.100 flat
from 2000 (line 323); movemarker .267/.809, curve 0/.067/.267/.267, loss
.315 highest (line 325); the other three held-out families reach .933-1.000
in-distribution and are exonerated (lines 321-324). Held-out comparators for
both target families are exact 0.000 (lines 323, 325). One primary mechanism
per family below; no generator, vocab, or schedule change is proposed.
Design only in this section: no code edited, no run launched.

### 1. `i_sizerank`: scalar RANK head (chosen; size-bucket tokens rejected)

Generator facts the design may rely on (`gen_i`, proto lines 132-152): exactly
3 objects, sizes sampled without replacement so sizes are distinct (line 135),
colours distinct (line 136), non-overlapping rectangles; output keeps the
same cells and recolours each object by size rank, largest=C1, mid=C2,
smallest=C3 (line 149-151).

Rejected alternative: emitting a size-bucket token before each object's
colour (the obj interface already emits `I{size}` per object, line 293, yet
cellular per-cell colour emission still has to repeat one global rank
decision for every cell of every object). A bucket prefix keeps autoregressive
per-cell emission, so a single rank error can still be emitted inconsistently
across an object's 1-6 cells. The chosen mechanism removes per-cell colour
emission for this family entirely.

Head form (chosen): one scalar score per object, read at the object's last
cell position in the input.

- Objects are parsed from the *input* grid only, with existing
  `parse_grid` (lines 236-248) and `find_components` (lines 250-285: 4-connected
  same-colour components, cells sorted, objects in canonical anchor order,
  line 284). Distinct input colours (line 136) plus the same-colour rule
  (line 265) make parsed components coincide with generator objects even if
  rectangles touch.
- Score position `pos_k`: the prompt index of object k's last cell (max cell
  in sorted order), in the plain prompt `BOS <inp> SEP` (line 426). Position
  mapping: scan input tokens row-major skipping `NL`/prefix tokens (cell
  order is the `grid_tokens` order, lines 32-37), prompt index = token index
  + 1 (BOS offset). At its last cell a causal trunk position (mask lines
  444-447) has seen all of that object's own cells, so the score can be a
  local size function; it has not seen later objects, by design (see Risks).
- Score: `s_k = Linear_rank(ln h[pos_k])`, one `nn.Linear(256, 1)` created
  only when gated on (in `LM.__init__`, lines 454-457), applied to the final
  LayerNorm hidden (line 463/466 plumbing, Section 3).

Training loss (added to, not replacing, the existing token CE at line 543;
CE weight stays 1.0 as trunk representation shaping, its logits are unused
at gated decode):

- Parsed size `size_k = len(cells_k)`; target `t_k = (n-1) - rank_k` where
  `rank_k` is k's index in descending-size order (n=3, so targets are
  2/1/0 for largest/mid/smallest).
- Pairwise (listwise over the 3 pairs): `L_pair = mean over pairs with
  size_a > size_b of softplus(-(s_a - s_b))`.
- Regression anchor: `L_reg = 0.5 * mean_k (s_k - t_k)^2` (fixes the absolute
  scale pairwise-only loss would leave free, which the causal-local score
  needs).
- `L_rank = L_pair + L_reg`, averaged over sizerank rows present in the
  batch (Section 3 masking). Total loss = `CE_all + L_rank`.

Decode (deterministic assembly, replaces `generate`, lines 476-500, for this
family only):

1. Parse the eval input grid (dims, objects, cells, input colours) as above.
2. One full trunk forward over the plain prompt with hidden return
   (Section 3); read `s_k` at each `pos_k`.
3. Sort objects by `(-s_k, anchor_cell, input_colour)` and assign
   `C{rank+1}` (rank 0 = largest = C1, matching line 149). Tie rule: exact
   score ties go to the earlier anchor cell, then lower input colour.
   Ground-truth sizes are always distinct (line 135), so this rule is never
   needed for a correct assignment; it only makes a collapsed head
   deterministic.
4. Assemble the cellular output: zero grid of input dims, fill each parsed
   object's own cells with its assigned colour, emit via `grid_tokens`
   (lines 32-37). Geometry/background are copied from the parsed input, so
   the only modelled decision left is the rank order. Score with existing
   `score` (lines 509-515). If no objects parse, fall back to `generate`.
- Diagnostic reported beside exact/cell: pairwise rank accuracy
  (fraction of the 3 pairs ordered correctly by score).

### 2. `d_movemarker`: pointer head over positions (chosen)

Generator facts (`gen_d`, lines 80-85): 1D length L=8..12, exactly one `M`
at position p, input appends goal token `P{t}` with t != p, output swaps
positions p and t. The current failure is implicit: the marker's output
position exists only as the step at which AR emission happens to emit `M`.

Head form: query from the SEP position, keys from per-cell hidden states.

- Query: `q = W_q h_SEP`, where SEP is the last prompt position (plain
  prompt index `len(inp)+1`: BOS + inp + SEP, line 426). SEP is the only
  input-side position that has causally seen both the `M` cell and the
  appended `P{t}` token; the hidden at `M` itself has not seen `P{t}`.
- Keys: `k_i = W_k h[1+i]` for cell positions i=0..L-1 (prompt index 1+i,
  BOS offset), `W_q`/`W_k` are `Linear(256, 256, bias=False)`, gated on.
  Keys are contextual position states: they carry the LM position embedding
  added at line 459 (`pos`, line 455), which is what makes position i
  addressable.
- Pointer logits: `l_i = (q . k_i) / sqrt(256)`, softmax over exactly the
  L candidate positions of this example.

Training loss: `L_ptr = CrossEntropy(l, t)`, target t = index of `M` in the
ground-truth output (`out.index("M")`; parity-checked to equal the parsed
`P{t}` value), averaged over movemarker rows in the batch. Total =
`CE_all (line 543, weight 1.0, trunk shaping only) + L_ptr`; pointer logits
are not emitted tokens and never enter the LM CE.

Decode (replaces `generate` for this family only): one forward over the
plain prompt, `i* = argmax_i l_i`, then deterministic assembly
`out = input cells; swap(out[p], out[i*])` with p = `inp.index("M")`,
emitted as the cellular token list and scored by `score` (lines 509-515).
If `i* == p` the output is the unchanged input (self-swap); that is an
honest argmax error, not a retry with second-best.

Exactly which tokens the pointer replaces: the implicit AR decisions that
(a) emit `M` at output step t and (b) emit the displaced cell value at
output step p. Because every other output cell is a copy of the input cell
at the same index (line 84), gated decode assembles the whole output
deterministically from (p, i*, input cells). What remains autoregressive:
nothing at decode for this family. The input encoding is one trunk forward;
the retained training CE (line 543) still trains output-token logits as an
auxiliary, but gated decode ignores them. All non-gated families keep the
unchanged `generate` path (lines 476-500).
Guard: if the input does not contain exactly one `M`, fall back to
`generate` and count the fallback (generator guarantees one, line 83).
Diagnostic beside exact/cell: pointer accuracy (fraction `i* == t`).

### 3. Shared gating: per-family flags, other families untouched

Proto precedent already branches per interface/family (`make_example`
lines 422-425; `evaluate` render branch lines 565-570), so head gating fits
the proto; the engine single-path rule does not bind this design.

- Flags: `--rank-head` and `--pointer-head` (`store_true`, added beside
  `--interface` line 605 / `--train-families` line 607), recorded in the
  results config dict (lines 630-631). Stage runs enable exactly one.
  Either flag requires `--interface cell` and `--arms plain`: obj/ord
  re-encodes inputs (lines 422-425) and the scratchpad echo duplicates the
  input (line 427), both of which change the position mapping; fail fast at
  parse time instead of silently misaligning positions.
- Model: `LM.__init__` (lines 454-457) gains `rank_head=False,
  pointer_head=False` kwargs; head modules are created only when requested,
  so flags-off state_dicts and checkpoints are unchanged. `train_arm`
  passes the flags at model creation (line 521).
- Hidden plumbing: `LM.forward` (lines 458-466) computes `h = ln(x)` once,
  `logits = head(h)`, and returns `(logits, h)` only when a new
  `return_hidden=False` kwarg is set. Default behaviour, including the KV
  path used by `generate` (lines 487, 497), is byte-identical logits.
- Family masking in training: data tuples carry no family label
  (`make_example` returns toks/prompt/inp/out, line 428), and deriving the
  family from input shape is unreliable in mixed batches. So `main`'s data
  loop (lines 637-641, where `fam` is known) builds a parallel
  `aux_labels` list (rank payload {positions, sizes, targets} or pointer
  payload {key_positions, sep_pos, target, p, L}, else None), passed to
  `train_arm(..., aux_labels=None)` (line 518). The batch loop (lines
  538-545) adds the head loss only for rows whose payload is present and
  normalizes over those rows, so single-family Stage 1 and mixed Stage 2
  use the same code path. Length-bucketed batches (lines 531-536) mean some
  mixed batches contain no target rows; their head term is 0 that step.
- Decode gating: `evaluate` (line 555) gains `rank_head`/`pointer_head`
  params (call sites: curve eval line 547, final eval line 650). At the top
  of the per-family loop (line 557): `i_sizerank` + rank flag -> rank
  assembly; `d_movemarker` + pointer flag -> pointer assembly; everything
  else falls through to the existing `generate`/`score` path (lines
  559-573) unchanged. Mid-training curve evals therefore exercise the same
  gated decode (line 547-549, `model.train()` already restored).
- Interference verdict: by construction neither head can alter another
  family's path when its family gate is off; the only shared-surface risks
  are the `forward` refactor and the extra unused parameters, both covered
  by the flags-off parity check in Section 5. Note `plain.pt` is overwritten
  every run (lines 649, 653): copy checkpoints per run, and treat the
  per-run `--out` JSON (with flags in config) as the record, as in the
  control (lines 316-317).

### 4. Gates and protocol (Stage 1 in-distribution, then Stage 2)

Stage 1 (per family, independent promotion): cellular plain, single-family
via `--train-families`, 5000 steps, batch 32, lr 6e-4, pool 1000, eval 30,
seed 0 only (1-seed triage, labelled as such; no 2-seed claim), curve at
500/1000/2000/5000. Gate at step 5000: sizerank exact >= 0.70 (21/30;
control .100) and/or movemarker exact >= 0.70 (control .267). The two gates
pass/fail independently.

```
cd /home/sehaxe/dormouse2/train
# Stage 1a sizerank (gate: exact >= .70 @5000 seed0)
CUDA_VISIBLE_DEVICES=1 .venv/bin/python tools/abstract_puzzles_proto.py --device cuda \
  --steps 5000 --batch 32 --per-family 1000 --eval-per-family 30 --threads 4 \
  --lr 6e-4 --seed 0 --arms plain --interface cell --train-families i_sizerank \
  --rank-head --eval-at 500,1000,2000,5000 \
  --out runs/abstract_puzzles/results_rank_s0.json
# Stage 1b movemarker (gate: exact >= .70 @5000 seed0)
CUDA_VISIBLE_DEVICES=1 .venv/bin/python tools/abstract_puzzles_proto.py --device cuda \
  --steps 5000 --batch 32 --per-family 1000 --eval-per-family 30 --threads 4 \
  --lr 6e-4 --seed 0 --arms plain --interface cell --train-families d_movemarker \
  --pointer-head --eval-at 500,1000,2000,5000 \
  --out runs/abstract_puzzles/results_ptr_s0.json
```

Stage 2 (only for a family that passed Stage 1): multifamily retest with
the 7 train families plus the target family, same head flag, seed 0, 5000
steps; gate = target-family exact >= 0.30 (the original held-out gate,
lines 64 and 130-132) against the 0.000 cellular comparator, reporting all
families so multi-task interference is visible. Honest label: this is
*instance*-held-out (eval seeds `900000+...`, lines 624/644, verified
disjoint from train seeds in the control, lines 312-314), not
family-held-out: a head supervised only by its own family's labels cannot
be tested zero-shot on a family excluded from training (its head would be
untrained). Stage 2 therefore tests whether the emission fix survives the
original multi-family setting; it does not resurrect an induction claim.

```
# Stage 2a (only if 1a passes): sizerank in multifamily mix, exact >= .30 gate
CUDA_VISIBLE_DEVICES=1 .venv/bin/python tools/abstract_puzzles_proto.py --device cuda \
  --steps 5000 --batch 32 --per-family 1000 --eval-per-family 30 --threads 4 \
  --lr 6e-4 --seed 0 --arms plain --interface cell \
  --train-families a_revseg,b_ap,c_copycount,e_grav2d,f_holes,j_grav3d,l_bfs,i_sizerank \
  --rank-head --eval-at 500,1000,2000,5000 \
  --out runs/abstract_puzzles/results_rank_stage2_s0.json
# Stage 2b (only if 1b passes): movemarker in multifamily mix, exact >= .30 gate
CUDA_VISIBLE_DEVICES=1 .venv/bin/python tools/abstract_puzzles_proto.py --device cuda \
  --steps 5000 --batch 32 --per-family 1000 --eval-per-family 30 --threads 4 \
  --lr 6e-4 --seed 0 --arms plain --interface cell \
  --train-families a_revseg,b_ap,c_copycount,e_grav2d,f_holes,j_grav3d,l_bfs,d_movemarker \
  --pointer-head --eval-at 500,1000,2000,5000 \
  --out runs/abstract_puzzles/results_ptr_stage2_s0.json
```

Wall estimates (from control walls 115-123s per single-family 5k GPU run,
lines 315-316, and multi-family train walls 125-129s at line 99): Stage 1
~120-135s per family (head overhead is one Linear / two 256x256 projections
per sequence, eval decode is one forward vs ~90 greedy steps); Stage 2
~140-180s per run including curve evals. Both Stages sequential on one GPU:
~9-11 min compute worst case if both families promote, excluding poll wait.

Device discipline: poll GPU1 (`nvidia-smi --query-gpu=memory.used
--format=csv,noheader -i 1`) until used < 2 GiB, pin
`CUDA_VISIBLE_DEVICES=1` with `--device cuda` as in prior GPU sections;
never kill or displace a tenant process to free the card. CPU fallback only
if loadavg < 30, and only after a timed 100-step probe re-estimates the
wall (control walls are GPU walls; a blind 5000-step CPU launch is not
authorized by them).

### 5. Implementation plan (proto only, data generation unchanged)

Exact touchpoints in `tools/abstract_puzzles_proto.py`:

- `LM.__init__` (lines 454-457): add kwargs + gated `rank_head`
  (`Linear(256,1)`), `ptr_q`/`ptr_k` (`Linear(256,256,bias=False)`).
- `LM.forward` (lines 458-466): single `h = ln(x)` computation,
  `return_hidden` kwarg, default return unchanged (KV path included).
- New helpers beside `make_example` (after line 418): `cell_positions(inp)`
  (row-major prompt-index map, Section 1), `rank_aux(inp)` (positions,
  sizes, targets via `parse_grid`/`find_components`), `pointer_aux(inp,
  out)` (key/sep positions, target, p, L), `rank_decode(model, inp)`,
  `pointer_decode(model, inp)` (single forward + assembly; also return the
  diagnostic accuracy inputs).
- `train_arm` (line 518 signature, line 521 model creation, lines 538-545
  loop): accept `aux_labels`, gather hidden at payload positions per row
  (batch 32 Python loop is acceptable at proto scale), add masked
  `L_rank`/`L_ptr` to the existing CE (line 543).
- `evaluate` (line 555 signature, line 557 loop head, lines 650/547 call
  sites): gated branches before `generate` (line 559), diagnostic keys
  added to the result dict (line 572).
- `main` (argparse lines 596-610, config lines 630-631, data loop lines
  637-641, `train_arm` call line 648): two flags, plain+cell validation,
  config recording, parallel `aux_labels` construction.
- No change to `gen_d` (lines 80-85), `gen_i` (lines 132-152), `FAMILIES`
  (lines 213-218), or vocab (line 27): all supervision is derived post-hoc
  from existing inp/out via the parsers above.

LOC estimate (new/changed lines, single file): shared plumbing (flags,
config, forward refactor, signatures) ~25; sizerank (aux builder + head +
loss + decode + diagnostics) ~55-65; movemarker (aux builder + projections
+ loss + decode + diagnostics) ~45-55. Total ~125-145 if both implemented,
~85-90 for either family alone.

Required self-generation/parity checks before any training run (new
`--emission-parity` flag beside `--parity-check` line 608, dispatch at
lines 613-614, modelled on `parity_check` lines 400-417):

1. GT-assembly parity, 200 seeds/family: rank assembly from parsed input +
   size-derived ranks reproduces generator `out` cell-for-cell; pointer
   swap using parsed `P{t}`/GT target reproduces `out`. Must be 200/200
   each before training (the analog of the obj/ORD parity re-pass at
   lines 268-269).
2. Flags-off regression: two LMs at the same seed (trunk weights copied),
   gated vs ungated: `generate` outputs token-identical on sample prompts
   and default-forward logits allclose. Guards the Section 3 refactor.
3. Smoke train: 20 steps, batch 32, single family per head on CPU: losses
   finite, head term > 0 / present in log, gated `evaluate` returns
   exact/cell plus the diagnostic key.
4. Review check: diff touches no generator lines above; `--parity-check`
   (existing obj/ORD parity) still passes.

Risks, in order:

1. Rank score locality: `s_k` at the last cell has not seen later objects
   (causal mask lines 444-447), so ordering must emerge from a globally
   calibrated local size encoding under the pairwise + regression targets.
   If Stage 1 fails with pairwise accuracy ~chance while cell diagnostics
   look sane, the binding constraint is this calibration, not emission;
   the fallback variant (scores read at post-input query positions) is a
   separate design, not a tuning knob added mid-triage.
2. Pointer binding: early keys have not seen `P{t}` or the `M` cell, and
   the target is a sequence-position index (BOS-offset mapping 1+i vs
   cell index i) — an off-by-one in `pointer_aux` is the most likely silent
   bug; parity check 1 plus pointer-accuracy diagnostic are the guards.
   `W_k` must extract position information from contextual hiddens.
3. Rank ties: ground truth cannot tie (line 135), but a collapsed head can
   emit near-equal scores; pairwise loss + regression anchor oppose
   collapse, and the deterministic tie rule (Section 1) bounds the damage
   to ordering errors only. Log near-tie rate in the smoke check.
4. Multiple markers: generator guarantees exactly one `M` (line 83); the
   fallback-to-`generate` guard covers violations, but a future
   multi-marker variant would need per-marker queries with an assignment
   loss. Out of scope here.
5. Attribution: retained CE (weight 1.0) shapes the trunk, so a Stage 1
   pass credits "head + deterministic assembly" as the emission fix, not
   the head learning counting in isolation. Conversely a fail falsifies
   this combined design at seed 0 triage; no loss-weight tuning within the
   same triage, and no Stage 2 promotion without the >= 0.70 gate.

## Emission-head Stage 1 run (2026-12-13, seed0, GPU1): both gates PASS, Stage 2 not run

Implementation (proto only, `tools/abstract_puzzles_proto.py`, +211/-18 lines
vs pre-change): `--rank-head`/`--pointer-head` (plain+cell only, fail-fast
otherwise), gated `LM` heads (`Linear(256,1)`; `ptr_q`/`ptr_k`
`Linear(256,256,bias=False)`) created only when requested, `return_hidden`
forward refactor with byte-identical default logits, family-masked
`aux_labels` from `main`'s data loop, `L_rank=L_pair+0.5*MSE` /
`L_ptr=CE` added to retained CE (weight 1.0), per-family deterministic
assembly decode in `evaluate` (other families keep unchanged `generate()`),
diagnostics `rank_pair_acc`/`rank_tie_rate` and `pointer_acc`/`fallbacks`
in the result JSONs. No generator/vocab/`src/` change.

Parity gates before any training (all pass):
- GT assembly round-trip via the decode assembly path (`--emission-parity`):
  rank 200/200, pointer 200/200.
- Flags-off identity: internal gated-vs-ungated `generate` identical and
  logits bitwise equal (6 prompts); externally, a pre-change seed ckpt
  (saved from pre-change code) and `ctrl_i_sizerank.pt`/`ctrl_d_movemarker.pt`
  load strict into the new flags-off LM and reproduce pre-change greedy
  grids bitwise on 6 eval prompts/family for each ckpt (24 grids total).
- Pre-existing `--parity-check` still PASS (3600/3600). 20-step CPU smoke
  per head: finite losses, aux term present (>0), gated `evaluate` returns
  exact/cell plus diagnostics, 0 fallbacks.

Protocol: single-family, seed0, 5000 steps, batch32, lr6e-4, pool1000 train,
eval30 unseen same-family, cellular plain, curve @500/1000/2000/5000.
GPU1 poll: 27MiB used (<2GiB) before each run, pinned
`CUDA_VISIBLE_DEVICES=1`; no tenant killed, no restart needed, no CPU
fallback used. Checkpoints copied per run (plain.pt is overwritten):
`rank_s0.pt`, `ptr_s0.pt`; records are the `--out` JSONs below.

| family (head) | exact/cell @5000 | curve exact @500/1000/2000/5000 | in-dist comparator | diagnostic @5000 | gate >=0.70 |
|---|---|---|---|---|---|
| i_sizerank (--rank-head) | .800 / .959 | .867/.933/.833/.800 | .100 | rank_pair_acc .922, tie_rate .000, fallbacks 0 | PASS |
| d_movemarker (--pointer-head) | .833 / .955 | .033/.900/.933/.833 | .267 | pointer_acc .833, fallbacks 0 | PASS |

Walls (JSON total): sizerank 482.2s (train 472s), movemarker 368.8s
(train 359s) — 3-4x the design's 120-135s estimate, from per-row Python
aux-loss ops in `train_arm`, not head FLOPs; runs were not contention-killed
and exited 0. Records: `runs/abstract_puzzles/results_rank_s0.json`,
`runs/abstract_puzzles/results_ptr_s0.json`.

Top risk for the Stage 2 decision: both heads peak at 1000-2000 steps and
decline by 5000 (rank .933->.800; pointer .933->.833) while final aux loss
is ~0.24 (rank) / ~0.000 (pointer), so late training erodes eval ordering/
pointing despite in-dist fit; margins over the gate are 3-4 of 30 items.
Stage 2 was NOT run in this task (manager decides after this report).

## Emission-head Stage 2 run (2026-12-13, both heads multifamily, instance-heldout): rank PASS, pointer FAIL

Protocol: cellular plain, 9 train families (`a_revseg,b_ap,c_copycount,
e_grav2d,f_holes,j_grav3d,l_bfs,i_sizerank,d_movemarker`), BOTH
`--rank-head --pointer-head`, 5000 steps batch32 lr6e-4, pool1000/family,
eval30/family, curve @500/1000/2000/5000. GPU1 was free at first poll
(30MiB <2GiB) and stayed free, so seed1 was also run; pinned
`CUDA_VISIBLE_DEVICES=1`, no tenant killed, no restart, no CPU fallback.
Walls: seed0 209.1s, seed1 214.4s total (train 199s/204s). No proto code
change in Stage 2 (file identical to Stage 1 version). Checkpoints
`stage2_both_s0.pt`/`stage2_both_s1.pt`; records
`results_stage2_both_s0.json`/`results_stage2_both_s1.json`.
LABEL: sizerank/movemarker results below are instance-heldout (unseen
instances of in-train families), NOT a family-heldout induction test.

| family (seed) | exact/cell @5000 | curve exact @500/1000/2000/5000 | diagnostic @5000 | gate >=0.30 |
|---|---|---|---|---|
| i_sizerank (s0) | .900/.983 | .267/.667/.733/.900 | rank_pair_acc .967, tie .000 | PASS |
| i_sizerank (s1) | .733/.946 | .367/.567/.833/.733 | rank_pair_acc .911, tie .000 | PASS |
| d_movemarker (s0) | .167/.757 | .033/.067/.100/.167 | pointer_acc .167 | FAIL |
| d_movemarker (s1) | .200/.773 | .067/.067/.033/.200 | pointer_acc .200 | FAIL |

Fallback count is 0 everywhere (fallbacks=0 in both JSONs).

Train-family regression guard vs supplied cellular multifamily 5k ranges
(exact unless cell marked; exacts stated for all):

| family | s0 exact/cell | s1 exact/cell | cellular comparator | verdict |
|---|---|---|---|---|
| b_ap | 1.000/1.000 | 1.000/1.000 | 1.000 | OK both |
| c_copycount | .800/.937 | .767/.898 | .87-.97 | BELOW both |
| f_holes | .700/.990 | .700/.984 | .83-.90 | BELOW both |
| j_grav3d | .533/.983 | .233/.966 | .77-.87 | COLLAPSE both (cell stays .97-.98) |
| l_bfs | .500/.878 | .400/.846 | .50-.67 | s0 at low edge; s1 BELOW |
| a_revseg | .000/.349 | .000/.360 | cell .36-.44 | s0 marginally below (.349); s1 at low edge |
| e_grav2d | .000/.853 | .000/.862 | cell .86-.91 | s0 marginally below (.853); s1 in range |

Untouched family-heldout families (expected exact 0.000, no spillover):
g_moveobj s0 .000/.498, s1 .000/.346; h_symmetry .000/.403, .000/.400;
k_slicesym .000/.663, .000/.663. All exact 0.000 both seeds.

Curve-decline / checkpoint verdict: sizerank s0 is monotonic to .900@5000
(no decline); s1 peaks .833@2000 then falls exactly .100 to .733@5000,
meeting the >=.10 rule — recommend early-checkpoint selection if sizerank
is adopted (note: this run saved only the final checkpoint, so the 2000
checkpoint would need a re-run with per-curve checkpointing). Movemarker
peaks at 5000 in both seeds (s1 .200) despite failing the gate, so early
selection would not help it. Pointer diagnostic on eval30 (saved ckpts):
mean |i*-t| 2.27 (s0) / 2.80 (s1), off-by-one only 6/25 and 8/24 errors,
no consistent accuracy pattern by L or |t-p| across seeds — in the
multifamily mix the pointer head is binding at seed level, not a clean
off-by-one. Rank survives the mix (pair_acc .91-.97); pointer does not
(.17-.20 vs .833 single-family).

## Emission-head Stage 2b run (2026-12-13, pointer-weight x3 + curve ckpts): pointer rescue FAIL, rank PASS via s0

Changes (proto only, +28/-3 lines): `--pointer-weight` (float, default
1.0) multiplies the pointer term in `train_arm`
(`tools/abstract_puzzles_proto.py:698`,
`t=torch.stack(ptr_terms).mean()*pointer_weight`); `--save-curve-ckpts`
saves checkpoints at steps 1000/2000 in `train_arm` (:707-709) and at
5000 in `main` (:865-867), named `<out-stem>_step{1000,2000,5000}.pt`.
Stage 2 effective pointer weight before this change was exactly 1.0:
per-row `F.cross_entropy` averaged over movemarker rows present in the
batch, added unweighted to CE (rank term likewise unweighted). Default
1.0 reproduces Stage 2 exactly (x1.0). `best_per_family` (:766) selects,
per family, the checkpoint among {1000,2000,5000} with max exact on the
val-30 set (earliest step on ties); the selection set is the reporting
set (30/family), so best numbers carry selection bias — final-5000 is
reported side by side below. Rank head/loss unchanged. Smoke: 20-step
multifamily CPU runs at weights 1.0/3.0 finite with diagnostics;
`--emission-parity` still PASS.

Protocol: as Stage 2 (9 families, both heads, cell plain, 5000 steps
batch32 lr6e-4, pool1000, eval30) plus `--pointer-weight 3.0
--save-curve-ckpts`. GPU1 free at poll (30MiB <2GiB) and stayed free;
seed0+seed1 both run, pinned `CUDA_VISIBLE_DEVICES=1`, no kills/restarts,
no CPU fallback. Walls 218.5s (s0) / 218.7s (s1) total. Records
`results_stage2b_s0.json`/`results_stage2b_s1.json`; curve ckpts
`results_stage2b_s{0,1}_step{1000,2000,5000}.pt` kept. Instance-heldout
label as in Stage 2 (target families in-train).

| family | best-ckpt exact/cell (step, s0/s1) | final-5000 exact/cell (s0/s1) | gate |
|---|---|---|---|
| i_sizerank | .867/.975 (@5000), .800/.958 (@2000) | .867/.975, .800/.953 | best >=.833 either seed: PASS via s0 (.867); s1 .800 below |
| d_movemarker | .133/.740 (@2000), .133/.749 (@1000) | .067/.725, .100/.738 | best >=.30: FAIL both |

Pointer diagnostic at best ckpts (eval30): ptr_acc .133 both seeds,
mean|i*-t| 3.33 (s0@2000) / 3.00 (s1@1000), worse than Stage 2 weight-1
(.167/.200, mean|err| 2.27/2.80). On pointer-heavy batches late in
training the aux term (already x3) still reads ~4-8, i.e. unweighted ptr
CE ~1.3-2.6, near chance for L=8-12, while final total loss rose to
1.53/1.41 (Stage 2: 1.04/0.99). Verdict: conflicted, not merely diluted —
tripling the weight amplifies a gradient the shared trunk cannot fit in
the mix and degrades the rest of the mix (below). Weight-up rescue is
rejected; default stays 1.0.

Regression guard (best=final@5000 for these families both seeds; gates
grav3d >=.50, copycount >=.77, holes >=.73): j_grav3d .467/.133 FAIL
(Stage 2 .533/.233), c_copycount .700/.533 FAIL (.800/.767),
f_holes .700/.600 FAIL (.700/.700), l_bfs .333/.400 (below .50 floor,
not gated this round), b_ap 1.000/1.000 intact, a_revseg exact .000
cell .358/.342, e_grav2d exact .000 cell .845/.847. Untouched
family-heldout exact 0.000 both seeds (moveobj/symmetry/slicesym).
Mix-collision families by name: j_grav3d, c_copycount, f_holes.
Next step (manager decides): do not pursue pointer weight tuning in-mix;
pointer needs gradient isolation from the shared trunk (or stays
single-family only), while rank-head + checkpoint selection is the
surviving Stage 2b change.

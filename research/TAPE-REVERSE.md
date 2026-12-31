# Tape reversal: why copy/reverse die at length 32, and a content-tape fix that could not be tested at scale

2026-12-11. CPU only. No src changes, no commit. Proto: `tools/tape_reverse_proto.py`.
Runs: `runs/tape_reverse_proto/` (logs in `logs/all_runs.log`).

## Verdict

**Gate not met. No fix claimed.** The full-scale harness cannot run in the CPU budget
(~11 s/step at 3L/768, see below), and at the largest CPU-feasible scale (3L/128) the
reverse task never learns even in-distribution, so the length-generalisation question
cannot be answered here. The architectural defect found in the stock tape is real and
is stated below; the shared content-addressed replacement is implemented in the proto
but its length-32 behaviour is unmeasured, not validated.

## Harness paths found

- Tape: `src/dormouse_train/model/tape.py` — `Tape:36`, `content_address:59`,
  `visible:74`, `move:117` (shift/content blend, `src/.../tape.py:124-128`).
- Application: `src/dormouse_train/model/loops.py:671` (`apply_tape`), called once per
  forward at `loops.py:359` (after the extra pass blocks, before the head).
  Tape construction `model/model.py:134`; `tape_state` reset every forward `model.py:475`.
- Training/eval harness: `tools/depth_reason.py` — `train_batch:201` (lengths 4-16),
  `build_model:250` (3L/768), `exact_match:344`, `train_one:477` (5000 steps, batch 8).
- Measured baseline: `runs/tape_visible/REPORT.md`, `run_arm.sh`, `diagnose.py`, and
  per-arm `metrics.json`. **Checkpoints are pruned**: `runs/tape_visible/copy_t2/` and
  `reverse_t2/` contain only `metrics.json`, no `ckpt.pt`, so the baseline cannot be
  re-evaluated without retraining.

## Root cause in the code (stronger than the shift-head hypothesis)

`apply_tape` flattens `h` to `[batch*seq, d]` and gives **each token position its own
independent tape bank** (`loops.py:682-685`). `move()` then blends a +/-1 shift with
content addressing, the position writes at those weights, and reads back at the *same*
weights (`loops.py:696-698`). Consequences:

1. A position's tape only ever contains that position's own hidden state. No tape
   operation moves information between tokens; all cross-token retrieval is attention,
   whose learned position offsets are exactly what breaks at unseen lengths.
2. Write and read use identical weights in the same step, so even in principle the
   read returns (a smeared version of) what the same position just wrote.
3. The shift-vs-content choice in `move()` is therefore secondary: `move()` already
   mixes content addressing via a learned gate (`tape.py:127-128`), and neither branch
   can represent "fetch the token at the mirrored position" for a per-position bank.

So the tape being load-bearing at length 16 (`runs/tape_visible/REPORT.md`: zeroing the
unit read costs 0.12-0.18 nats) does not make it a sequence memory. At length 32/64 the
attention shortcut fails and there is no other path that ever held the other tokens.

## Fix form (proto only, `tools/tape_reverse_proto.py`)

`ContentTape(Tape)` subclass: `move()` is pure content addressing (shift head unused).
The proto wraps `loops.apply_tape` in-process (src untouched) with a **shared tape per
sequence**:

- Write: position *s* writes cell *s* through the existing erase/add projections
  (sequential +1 shift by construction; one cell per token, length-independent).
- Read: every position queries all written cells by cosine content
  (`normalize(key(h))` vs cells, temperature 16, causal mask cell <= query position,
  cells >= seq masked), softmax/gather, i.e. a KeyStore `read_all`-style read over the
  bank. No absolute position enters the read address, so a neighbour-token match
  (copy: successor cell; reverse: predecessor via the successor cell's bigram) learned
  at lengths 4-16 is the same match at 32/64.
- Read scaled by the stock `Tape.visible(mode="unit")`, as in tape_visible arm T2. Counters
  count one tape_write and one tape_read per token query (KeyStore `read_all` convention).

Confound stated plainly: content arm uses 160 cells (one per token; a length-64 document
is ~140 tokens) vs baseline 64. Passes (2), read mode (unit), data, seeds, and eval
functions are identical to the harness; scale is not (next section).

## Why full scale did not run (timing evidence)

3L/768, batch 8, stock tape, CPU, threads=20, on this box during the session:

```
10 steps: 111.19 s   ->  ~11.1 s/step -> 5000 steps ~ 15.4 h per arm
eval16 n=16, batch 4: 7.14 s (untrained model, early stop)
```

The machine also carried two other CPU jobs (load average 26-40), so the absolute
number is inflated; even at 5x faster it is >3 h/arm. The tape_visible arms recorded
449-512 s for 5000 steps, i.e. they ran on GPU. Under the CPU-only constraint the
identical model code was therefore run at 3L/128, batch 32 (steps below), threads=4.

## Baseline reproduction: differs at small scale (reported first, per instructions)

Full-scale metrics on disk (tape_visible T2, unit read, 5000 steps, n=200):

| arm | copy 16/32/64 | reverse 16/32/64 |
|---|---|---|
| T2 (64 cells, unit) | 193/0/0 | 200/0/0 |

Small-scale stock-tape baseline (3L/128, 500 steps x batch 32 = 16k docs, n=100):
**0/100 at every length for both tasks**, training loss plateau ~2.1-2.3 nats
(chance on the random letters is ~2.37 total; converged tape_visible loss is ~1.15-1.25).
So the small-scale baseline does *not* reproduce the measured 16-length success; it is
undertrained for this task family at this width, and "0 at 32" from it proves nothing.
The full-scale 0-at-32 baseline rests on the tape_visible metrics above, not on a rerun.

## Proto results (all arms, exact match)

Content arm: 1000 steps x batch 32 (32k docs), n=200. Baseline arm: 500 x 32, n=100.
Retry of the gate arm: content/reverse 3000 steps x batch 16 (48k docs), n=200.

| arm | task | steps | len16 | len32 | len64 |
|---|---|---|---|---|---|
| baseline (stock tape) | copy | 500x32 | 0/100 | 0/100 | 0/100 |
| baseline (stock tape) | reverse | 500x32 | 0/100 | 0/100 | 0/100 |
| content (shared tape) | copy | 1000x32 | 0/200 | 0/200 | 0/200 |
| content (shared tape) | reverse | 1000x32 | 0/200 | 0/200 | 0/200 |
| content (shared tape) | reverse | 3000x16 | 0/200 | 0/200 | 0/200 |

Teacher-forced target-token accuracy on the saved checkpoints (diagnostic, 16 docs x 20):
content/copy 0.359, content/reverse 0.109, baseline/reverse 0.097 (chance 1/26 = 0.038).
Copy is partially learning retrieval at this scale; reverse is not, in either arm.
Reverse training loss stayed ~2.2 nats flat from step 100 to 3000.

## Counters per test length (per forward, fixed batches)

Stock tape counts 1 write + 1 read per forward regardless of length. Content arm counts
per token query, so counts equal the sequence length and grow with test length (the
reads do not saturate); cells scored per query = written cells (seq len), masked causally.

| arm | len | seq len | tape_write/fwd | tape_read/fwd |
|---|---|---|---|---|
| baseline copy | 16/32/64 | 41/73/137 | 1 | 1 |
| baseline reverse | 16/32/64 | 44/76/140 | 1 | 1 |
| content copy | 16/32/64 | 41/73/137 | 41/73/137 | 41/73/137 |
| content reverse | 16/32/64 | 44/76/140 | 44/76/140 | 44/76/140 |

## Ablation

Zeroing the content read at test (`ContentTape.zero_read`) was run inside both content
arms at all lengths: accuracy stayed 0/200 everywhere. This is inconclusive, not a
collapse proof: the unablated accuracy is also 0, so there is no mechanism use to remove
at this scale. The ablation code path exists in the proto and will bite only once an arm
learns the task in-distribution.

## Deliberately not done / follow-ups

- No GPU run (CPU-only constraint). The decisive test is the same proto at 3L/768 on GPU
  (~450 s/arm by tape_visible timings): parameterise `--d-model/--layers` in
  `tape_reverse_proto.py` (currently fixed 3L/128) and run content vs stock, 5000 steps.
- No hyperparameter search at tiny scale (one retry at 3x steps was run; reverse remained
  flat). If a CPU-only answer is required, first find a scale/LR where stock reverse
  reaches >=90% at length 16; until then length-32 numbers are uninformative.
- Cells 160 vs 64 confound (above) must be controlled in any full-scale rerun, e.g. by
  giving the stock arm a shared-tape control with sequential writes and shift reads.

## Commands

```
# full-scale timing probe (3L/768, CPU): 10 steps = 111.19 s (quoted above)

# proto arms (all CPU; completed logs in runs/tape_reverse_proto/logs/all_runs.log)
CUDA_VISIBLE_DEVICES="" .venv/bin/python tools/tape_reverse_proto.py --arm content --task reverse --steps 1000 --threads 4 --eval-n 200 --eval-batch 16 --out runs/tape_reverse_proto/content_reverse
CUDA_VISIBLE_DEVICES="" .venv/bin/python tools/tape_reverse_proto.py --arm baseline --task reverse --steps 500 --threads 4 --eval-n 100 --eval-batch 8 --out runs/tape_reverse_proto/baseline_reverse
CUDA_VISIBLE_DEVICES="" .venv/bin/python tools/tape_reverse_proto.py --arm content --task copy --steps 1000 --threads 4 --eval-n 200 --eval-batch 16 --out runs/tape_reverse_proto/content_copy
CUDA_VISIBLE_DEVICES="" .venv/bin/python tools/tape_reverse_proto.py --arm baseline --task copy --steps 500 --threads 4 --eval-n 100 --eval-batch 8 --out runs/tape_reverse_proto/baseline_copy
CUDA_VISIBLE_DEVICES="" .venv/bin/python tools/tape_reverse_proto.py --arm content --task reverse --steps 3000 --batch 16 --threads 8 --eval-n 200 --eval-batch 16 --out runs/tape_reverse_proto/content_reverse_b16_s3000
```

Files changed: `tools/tape_reverse_proto.py` (new), `research/TAPE-REVERSE.md` (new).
Run outputs under `runs/tape_reverse_proto/` (ignored). No src changes, no commit.

---

# GPU rerun at full scale (2026-12-11, appended)

## Queue and device

First check: GPU free (412 MiB used, no compute apps). A JEPA arm-C training
(pid 3295955, `configs/step_jepa_c_arm.toml`, 800 steps, 3502-4152 MiB) then took
the GPU. Poll-waited; it finished at 16:06, at the end of the 10-minute budget,
and was never touched. All arms below ran after that on an RTX 5070 Ti (16 GiB),
device `cuda`, PyTorch 2.15.0+cu132. Train wall time per arm: 333-343 s for
5000 steps (tape_visible arms recorded 449-512 s including their eval probes).

## Protocol (tape_visible T2 recipe, matched)

3L/768 via `depth_reason.build_model` (passes=2, unit read, lr 3e-4, batch 8,
seed 7, 5000 steps, train lengths 4-16), `n=200` eval at 16/32/64. The proto
gained `--scale full` (delegates to `build_model`, then swaps in `ContentTape`
for the content arm), `--cells`, `--cpu`, GPU device moves in the train loop and
counter table, and a teacher-forced metric (argmax accuracy over target tokens
only, same draws as `exact_match`, seed + length). Stock arms use the untouched
stock `apply_tape`; content arms monkeypatch `loops.apply_tape` in-process only.

Reproduction gate: **passed**. Stock reverse16 = 200/200 (gate: >=180), matching
tape_visible T2 exactly (200/0/0). Stock copy = 200/0/0 here vs 193/0/0 recorded
(GPU nondeterminism / no mid-training probes; gate unaffected).

## Exact match (n=200) and teacher-forced target accuracy

| arm (64 cells) | task | exact 16/32/64 | TF target 16/32/64 |
|---|---|---|---|
| stock | reverse | 200/0/0 | 1.000/0.303/0.082 |
| stock | copy | 200/0/0 | 1.000/0.174/0.089 |
| content | reverse | 200/0/0 | 1.000/0.164/0.055 |
| content | copy | 195/0/0 | 0.998/0.314/0.099 |

Teacher-forced denominators: 3200/6400/12800 target tokens at 16/32/64.
All-token TF accuracy is in each `metrics.json` (prompt letters are random, so
it sits well below target accuracy at length 16).

## Tape counters per forward

| arm | len 16 | len 32 | len 64 |
|---|---|---|---|
| stock (copy and reverse) | write 1, read 1 | 1/1 | 1/1 |
| content reverse | 44/44 | 76/76 | 140/140 |
| content copy | 41/41 | 73/73 | 137/137 |

## Ablation (zero content read at eval, content arms)

| content arm | exact 16/32/64 ablated | TF target ablated 16/32/64 |
|---|---|---|
| reverse | 4/0/0 (was 200/0/0) | 0.809/0.078/0.024 (was 1.000/0.164/0.055) |
| copy | 13/0/0 (was 195/0/0) | 0.862/0.087/0.004 (was 0.998/0.314/0.099) |

The content read is load-bearing at length 16 (exact match collapses) and still
contributes teacher-forced accuracy at 32/64 (zeroing roughly halves reverse TF
and cuts copy TF32 from 0.314 to 0.087). It does not produce exact length
generalisation. Note the 16-length TF drop is much smaller than the exact drop:
attention alone carries most teacher-forced tokens at length 16, but
greedy free-running decoding needs the read.

## Cell-count caveat for the 64-cell content arm

`write_sequential` clamps position to `cells-1`, so at eval lengths 32/64
(seq 73-140 tokens) positions >=64 all write into cell 63. Training sequences
(<=44 tokens) never clamp. The 160-cell arm would avoid this, but the protocol
skipped it (next section), so the clamp is part of the measured 64-cell result,
not explained away.

## Arm 3 (content, 160 cells): skipped per protocol

Condition was "only if arm 2 shows any reverse32 > 0". Content-64 reverse32
exact = 0/200 (copy32 also 0/200), so the 160-cell arm was not run.

## Verdict

**Gate not met. No fix claimed.** The verdict gate (reverse32 >=100/200 with
copy32 >=160/200, cell-matched) fails on both numbers (0 and 0). At the scale
where the baseline demonstrably learns (stock reverse16 200/200), the shared
content tape does not generalise exact-match to length 32 either. Its read is
causally used (ablation above) and helps copy teacher-forced accuracy at
length 32 (0.314 vs stock 0.174), but exact match stays 0 at 32/64 for every arm.

## Commands (all from `/home/sehaxe/dormouse2/train`)

```
.venv/bin/python tools/tape_reverse_proto.py --arm baseline --task reverse --scale full --cells 64 --steps 5000 --batch 8 --seed 7 --eval-n 200 --eval-batch 4 --threads 8 --out runs/tape_gpu/stock_reverse_c64
.venv/bin/python tools/tape_reverse_proto.py --arm content --task reverse --scale full --cells 64 --steps 5000 --batch 8 --seed 7 --eval-n 200 --eval-batch 4 --threads 8 --out runs/tape_gpu/content_reverse_c64
.venv/bin/python tools/tape_reverse_proto.py --arm content --task copy --scale full --cells 64 --steps 5000 --batch 8 --seed 7 --eval-n 200 --eval-batch 4 --threads 8 --out runs/tape_gpu/content_copy_c64
.venv/bin/python tools/tape_reverse_proto.py --arm baseline --task copy --scale full --cells 64 --steps 5000 --batch 8 --seed 7 --eval-n 200 --eval-batch 4 --threads 8 --out runs/tape_gpu/stock_copy_c64
```

Logs: `runs/tape_gpu/logs/*.log`. Metrics and checkpoints: `runs/tape_gpu/<arm>/`.
CPU smoke checks (2 steps, both arms) ran before the GPU queue cleared:
`runs/tape_gpu/smoke_content/`, `runs/tape_gpu/smoke_baseline/`.
Files changed this rerun: `tools/tape_reverse_proto.py` (scale/device/TF/cells
flags), this appendix. No src changes by this agent (the dirty `src/` tree
predates this run), no commit.

---

# GPU rerun, 160 and 256 cells (2026-12-11, appended)

The 64-cell content arm above was confounded: `write_sequential` clamps
position to `cells-1`, and eval sequences reach 76 tokens (len32) and 140
(len64), so positions >=64 pile into cell 63 before reads. This section reruns
the content arm at 160 cells (clamp unreachable) and, conditionally, 256 cells,
same protocol as the GPU runs above (3L/768, passes 2, unit, lr 3e-4, batch 8,
seed 7, 5000 steps, train lengths 4-16, eval n=200 at 16/32/64). GPU was free
at the first check (412 MiB, no compute apps); no queue wait was needed.
Comparison framing: the stock tape has one 64-cell bank per token position, an
effectively unbounded total cell budget (seq x 64). A shared content bank of
160/256 cells total is the honest match for that at our sequence lengths, which
is why this section, not the 64-cell section, carries the verdict.

## Clamp verification at 160/256 cells

Max sequence length at any eval length is 140 tokens (reverse len64; copy
len64 is 137), from the per-forward tape counters in `metrics.json`
(tape_write = seq len: reverse 44/76/140, copy 41/73/137). Generation in
`exact_match` peaks at the same widths. The clamp line still exists in
`write_sequential` (`pos.clamp(max=cells-1)`), but at 160 cells the bound is
159 and at 256 it is 255, both unreachable. Direct check with synthetic
seq=140 inputs: `cells=160` gives exactly 140 occupied cells, cells 140-159
exactly zero, clamp never binds; same at 137 and at 256 cells. Zero positions
are clamped anywhere in these runs.

## Why 64, 160 and 256 cells train the identical function

Training documents are at most 44 tokens (reverse, length 16: BOS + prompt +
newline + target + newline + EOS). For any cell count >=44 the clamp is the
identity during training, and `read_all` masks cells at or after the query
position and beyond the sequence (score -1e9, softmax weight 0), so extra
cells cannot affect training reads. Tape parameters do not depend on cell
count. The three arms therefore train the same function; logs confirm it
(loss 6.0725 at step 0 and 1.1457 at step 4999 for reverse at every cell
count). At eval, 160 and 256 differ from each other nowhere (max seq 140 <
160); 64 differs only for query positions >=64, worth exactly 1
teacher-forced token at len64 (707 vs 708 for reverse, 1269 vs 1268 for copy).

## Results: exact match and teacher-forced target accuracy

| content arm | task | exact 16/32/64 | TF target 16/32/64 |
|---|---|---|---|
| 160 cells | reverse | 200/0/0 | 1.000/0.164/0.055 |
| 160 cells | copy | 195/0/0 | 0.998/0.314/0.099 |
| 256 cells | reverse | 200/0/0 | 1.000/0.164/0.055 |
| 256 cells | copy | 195/0/0 | 0.998/0.314/0.099 |

Reference (stock, from the section above): reverse TF 1.000/0.303/0.082, copy
TF 1.000/0.174/0.089, exact 200/0/0 both tasks. Note on the 256-cell trigger:
the instruction quoted stock TF reverse32 as 0.082; 0.082 is stock TF at
len64. Stock TF reverse32 is 0.303, above content's 0.164, so the trigger was
not met at equal length. The 256 arm was run anyway (GPU free) because the
quoted comparator was met literally (0.164 > 0.082), and it settles the
identity empirically: identical losses, identical TF counts.

TF detail, 160 cells (target tokens correct / total): reverse 3200/3200,
1050/6400, 707/12800. Copy 3195/3200, 2011/6400, 1269/12800. Content copy TF
at len32 (0.314) is above stock copy (0.174); content reverse TF at len32
(0.164) is below stock reverse (0.303).

## Ablation (zero content read at eval)

The proto runs the ablation inside every content run, so all three cell counts
carry it; the numbers are the same at 64, 160 and 256 cells (better arm is a
tie). Content-160: reverse exact 200/0/0 -> 4/0/0 ablated, TF 1.000/0.164/0.055
-> 0.809/0.078/0.024. Copy exact 195/0/0 -> 13/0/0, TF 0.998/0.314/0.099 ->
0.862/0.087/0.004. The read is causally used; removing it does not change the
length-32/64 exact result (already 0).

## Verdict

**Gate not met at 160 or 256 cells. No fix claimed.** reverse32 = 0/200 and
copy32 = 0/200 at every cell count, against a gate of >=100/200 and >=160/200.
Root cause is not the capacity/clamp bug: removing the clamp (160 cells)
changes exact match by nothing and teacher-forced counts by at most one token,
because training never sees sequences long enough for cell count, clamp, or
masking differences to bind. Exact-match length generalisation still fails;
only copy teacher-forced accuracy at len32 improves over stock. Per protocol:
stop here, no further cell scaling.

Wall times: 160-cell train 330.8 s (reverse) / 330.9 s (copy), 813 s process
total for both including evals and ablations. 256-cell train 342.8 s / 337.6 s,
837 s total.

## Commands (all from `/home/sehaxe/dormouse2/train`)

```
.venv/bin/python tools/tape_reverse_proto.py --arm content --task reverse --scale full --cells 160 --steps 5000 --batch 8 --seed 7 --eval-n 200 --eval-batch 4 --threads 8 --out runs/tape_gpu/content_reverse_c160
.venv/bin/python tools/tape_reverse_proto.py --arm content --task copy --scale full --cells 160 --steps 5000 --batch 8 --seed 7 --eval-n 200 --eval-batch 4 --threads 8 --out runs/tape_gpu/content_copy_c160
.venv/bin/python tools/tape_reverse_proto.py --arm content --task reverse --scale full --cells 256 --steps 5000 --batch 8 --seed 7 --eval-n 200 --eval-batch 4 --threads 8 --out runs/tape_gpu/content_reverse_c256
.venv/bin/python tools/tape_reverse_proto.py --arm content --task copy --scale full --cells 256 --steps 5000 --batch 8 --seed 7 --eval-n 200 --eval-batch 4 --threads 8 --out runs/tape_gpu/content_copy_c256
```

Outputs: `runs/tape_gpu/content_{reverse,copy}_c{160,256}/` (metrics.json,
ckpt.pt), logs in `runs/tape_gpu/logs/`. Files changed this section:
`research/TAPE-REVERSE.md` only (proto unchanged). No src edits by this agent,
no commit.

---

# GPU rerun, train lengths 4-32 (2026-12-11, appended)

Question: was training-length coverage (4-16) the binding constraint on exact
match at 32, rather than tape form or cell count? Arms: content shared tape
with 320 cells (max eval sequence is 268 tokens at reverse-128, so 320 avoids
any clamp; copy-128 is 265) and stock tape (64 cells per position), both
trained on lengths 4-32, otherwise identical to the GPU runs above (3L/768,
passes 2, unit, lr 3e-4, batch 8, seed 7, 5000 steps). Eval n=200 at
16/32/64/128, exact + teacher-forced target accuracy + counters, ablation on
content. GPU free at first check; no queue wait. Proto changes this round:
`--train-high` (monkeypatches `depth_reason.TRAIN_HIGH` in-process only),
`--eval-lengths`, seen-token accounting. `depth_reason.py` untouched.

## Seen tokens (steps matched, tokens not)

Supervised tokens (mask sum over training) are identical across arms within a
task because the batch RNG stream depends only on seed and task:

| task | 4-32 supervised | 4-16 supervised (replayed exactly) | fed padded 4-32 | fed padded 4-16 |
|---|---|---|---|---|
| reverse | 1,878,878 | 1,240,388 (+51%) | 2,823,888 | 1,681,808 |
| copy | 1,760,868 | 1,121,872 (+57%) | 2,703,088 | 1,563,216 |

The 4-16 totals were recovered by replaying the exact training RNG streams
(the earlier metrics predate the accounting field; replay uses the same
`train_batch` sequence). So the 4-32 arms saw about 1.5x the supervised tokens
of the 4-16 arms at the same step count. That confound is inherent to the
steps-matched design and is stated, not hidden.

## Exact match (n=200) at 16/32/64/128

| arm (train 4-32) | reverse | copy |
|---|---|---|
| content 320 cells | 198/189/0/0 | 198/194/0/0 |
| stock 64/pos | 197/193/0/0 | 198/193/0/0 |

## Teacher-forced target accuracy at 16/32/64/128

| arm | reverse | copy |
|---|---|---|
| content 320 | 0.999/0.998/0.565/0.199 | 0.999/0.999/0.709/0.310 |
| stock | 0.999/0.999/0.462/0.116 | 1.000/0.999/0.569/0.147 |

Counts at len64: content reverse 7231/12800, stock 5913/12800; content copy
9072/12800, stock 7287/12800. The content read does raise teacher-forced
accuracy at extrapolated lengths (copy 0.709 vs 0.569 at 64; 0.310 vs 0.147 at
128) while exact match stays 0 for every arm at 64/128.

## Counters per forward

Content writes/reads equal sequence length: reverse 44/76/140/268, copy
41/73/137/265 at 16/32/64/128 (max 268 < 320 cells, no clamp). Stock: 1/1 at
every length, as before.

## Ablation (zero content read, content arms)

| content arm | exact ablated 16/32/64/128 | TF ablated 16/32/64/128 |
|---|---|---|
| reverse | 198/187/0/0 | 0.999/0.998/0.536/0.106 |
| copy | 63/57/0/0 | 0.934/0.961/0.362/0.051 |

At len64 (the requested ablation point): reverse TF 0.565 -> 0.536 (small),
copy TF 0.709 -> 0.362 (large); exact64 is 0 with and without the read in both
tasks. In-distribution the picture splits by task: reverse barely uses the
read once trained to 32 (exact32 189 -> 187 ablated; attention carries it),
while copy depends on it (exact32 194 -> 57 ablated). Mechanism use is real
for copy, weak for reverse, and neither produces exact extrapolation.

## Verdict

Coverage was the binding constraint for length 32, and only for length 32.
Both content and stock pass the in-distribution gate at 32 (189-194/200, gate
>=100) when trained on 4-32. Both fail exact match at 64 and 128 (0/200,
every arm, every task), so the fix verdict (content beats stock at 64 exact
by >=10/200 with copy64 >=100/200) is not met. Per the stated verdict rules
this is branch 2: **both arms pass 32 but fail 64, so the tape mechanism is
irrelevant to length extrapolation; length generalisation lives in
attention/positions, not in the tape. Stop the tape line.** Training coverage
moved the exact-match wall from 16 to 32 for both tape forms equally, which
is the control result this experiment was designed to detect. The one
content-specific effect, higher teacher-forced accuracy at 64/128, does not
convert to exact match at any length and does not change the verdict.

Wall times: train 390 s (content reverse), 345 s (stock reverse), 343 s
(content copy), 338 s (stock copy); 1934 s total script including all evals
and ablations.

## Commands (all from `/home/sehaxe/dormouse2/train`)

```
.venv/bin/python tools/tape_reverse_proto.py --arm content --task reverse --scale full --cells 320 --train-high 32 --eval-lengths 16,32,64,128 --steps 5000 --batch 8 --seed 7 --eval-n 200 --eval-batch 4 --threads 8 --out runs/tape_gpu/content_reverse_c320_t32
.venv/bin/python tools/tape_reverse_proto.py --arm baseline --task reverse --scale full --cells 64 --train-high 32 --eval-lengths 16,32,64,128 --steps 5000 --batch 8 --seed 7 --eval-n 200 --eval-batch 4 --threads 8 --out runs/tape_gpu/stock_reverse_t32
.venv/bin/python tools/tape_reverse_proto.py --arm content --task copy --scale full --cells 320 --train-high 32 --eval-lengths 16,32,64,128 --steps 5000 --batch 8 --seed 7 --eval-n 200 --eval-batch 4 --threads 8 --out runs/tape_gpu/content_copy_c320_t32
.venv/bin/python tools/tape_reverse_proto.py --arm baseline --task copy --scale full --cells 64 --train-high 32 --eval-lengths 16,32,64,128 --steps 5000 --batch 8 --seed 7 --eval-n 200 --eval-batch 4 --threads 8 --out runs/tape_gpu/stock_copy_t32
```

Outputs: `runs/tape_gpu/{content_reverse_c320_t32,stock_reverse_t32,content_copy_c320_t32,stock_copy_t32}/`,
logs in `runs/tape_gpu/logs/`. Files changed this section:
`tools/tape_reverse_proto.py` (length options, seen-token accounting),
`research/TAPE-REVERSE.md` (this section). No src edits by this agent
(the dirty `src/` tree predates these runs), no commit.

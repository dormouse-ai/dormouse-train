# Integrated production tape: does it learn copy/reverse in-model?

2026-12-12. CPU only. No commit. No src edits (no bug in the integrated
path blocked learning; loss moves and counters are exact, see below).
Harness: `tools/tape_inmodel.py` (new). Runs: `runs/tape_inmodel/`.

## Verdict

**Gate not met.** The production content tape does **not** learn copy in
1250 tiny-model steps: exact match 0/200 at lengths 8, 16 and 32
(gate: copy32 >= 0.80 and >= shift control + 20 pts). The read is
causally used (zeroing it drops teacher-forced accuracy at every
length), but use is not learning: TF32 is 0.126 after 1250 steps x
batch 32 (40k documents). Reverse and shift arms were run only as
short matched-config screening runs (below); with content copy at
0.00 the "+20 pts over shift" clause cannot pass regardless of the
shift number (exact match is bounded below by 0).

## Path used

Direct optimization loop on production modules, **not** the `dorm
train` CLI (the CLI ingests token files; there is no file corpus for
synthetic copy/reverse). The loop calls the production step function
`dormouse_train.train.step.train_step` (zero-grad -> `DormouseModel.loss`
-> backward -> clip 1.0 -> optimizer step) with `Tape` / `loops.apply_tape`
/ `DormouseModel` exactly as shipped. No proto Tape class, no monkeypatch
except the eval-time ablation (`Tape.read_all` -> zeros, in-process,
restored after).

Data: in-memory documents mirroring `tools/depth_reason.py`:
`[BOS] prompt \n target \n [EOS]`, one byte per token, vocab 257,
prompt `copy <letters>` / `reverse <letters>`, letters a-z uniform.
Loss mask (`--mask answer`): target tokens plus the terminating
newline only. One length per batch (`--same-length-batches`, lengths
uniform sampled 4-32 per step; this only removes padding waste, the
length distribution over steps is uniform 4-32 as specified).

## Main config (content copy arm)

ModelConfig pattern extended from `tests/test_tape.py::_tiny_tape_config`
(same fields, widths up because d64 did not move TF at all in probes):

- vocab 257, d_model 128, n_heads 4, n_kv_heads 2, head_dim 32,
  d_ffn 512, layers 3, seq_len 128, rope on
- loop_passes 2, full-stack loop (start 0.0, end 1.0), residual,
  loop_no_skip off
- tape_cells 128 (>= seq_len 128 and >= every width seen, max 72),
  tape_read_mode `unit`, tape_address_mode `content` (shift arm:
  identical except address mode)
- AdamW lr 2e-3, warmup 3%, cosine to 10% over planned steps,
  weight_decay 0, clip 1.0, batch 32, seed 7, threads 2, CPU
- planned 2500 steps; killed by the 2300 s command timeout at
  ~step 1350 under box load 45-52 (other loop agents saturated the
  20-core box; load average readings 31.8 / 45.9 / 52.7 during the
  session). Last periodic checkpoint: step 1250. All eval numbers
  below are that checkpoint.
- supervised (answer+terminator) tokens over 1250 steps: see
  `curve` probes; 40,000 documents seen.

Control choice: **shift mode, same cells (128)**, per instructions.
Shift counts 1 write/read per pass and never fires
`tape_content_reads` (unit-tested in `tests/test_tape.py`); content
counts per token query.

## Results: content copy, step-1250 checkpoint (n=200, greedy)

| length | exact | TF target acc | TF ablated | exact ablated |
|---|---|---|---|---|
| 8 | 0/200 (0.00) | 0.461 (737/1600) | 0.359 (574/1600) | 0/200 |
| 16 | 0/200 (0.00) | 0.215 (688/3200) | 0.148 (473/3200) | 0/200 |
| 32 | 0/200 (0.00) | 0.126 (804/6400) | 0.083 (529/6400) | 0/200 |

TF = teacher-forced target-token accuracy (chance 1/26 = 0.038).
Ablation = `Tape.read_all` replaced by zeros at eval (src untouched).
The read contributes at every length (+0.10 / +0.07 / +0.04 TF) but
exact match is 0 with and without it: mechanism use, not task learning.

## Counters (per forward, fresh Counters, one loss call)

Content mode, passes=2, so expected content reads = (passes-1) * width
= width. Batch 4 docs of the stated length; widths are doc_len-1.

| length | width | tape_write | tape_read | tape_content_reads | expected | match |
|---|---|---|---|---|---|---|
| 8 | 24 | 24 | 24 | 24 | 24 | yes |
| 16 | 40 | 40 | 40 | 40 | 40 | yes |
| 32 | 72 | 72 | 72 | 72 | 72 | yes |

Counts grow with length (24 < 40 < 72), equal tokens queried per the
per-token convention, no clamp/loud raises anywhere (cells 128 >=
max width 72; `write_sequential`'s seq>cells refusal never triggered).

## Loss / TF curve (main run, probes every 250 steps)

Same-length batches make per-step loss length-dependent, so read the
TF32 probe (n=48) as the curve:

| step | 250 | 500 | 750 | 1000 | 1250 |
|---|---|---|---|---|---|
| TF32 probe | 0.108 | 0.066 | 0.110 | 0.121 | 0.137 |
| step loss (that batch) | 3.01 | 3.15 | 2.55 | 1.97 | 2.46 |

Loss fell from 7.50 (step 0) into the 1.6-3.3 band but TF32 is flat
at ~0.11-0.14 (chance 0.038): no emergence by step 1250.

## Scale probes before the main run (all content copy, exact16 0/20)

| probe | config | steps | wall | loss | TF16 final |
|---|---|---|---|---|---|
| A | d64 L2 passes4 loop_no_skip, padded, threads8, lr3e-3 | 200 | 462 s | 6.03->3.30 | 0.000 (predicts newline everywhere) |
| B | d64 L2 passes2 residual, same-len, threads4, lr3e-3, answer mask | 300 | 77 s | 6.55->3.33 | 0.056 |
| C | B + mask=all | 300 | 75 s | 6.54->2.83 | 0.025 |
| D | d128 L3 passes2, lr2e-3 | 400 | 131 s | 7.50->2.55 | 0.106 |
| E | d256 L2 passes2, lr2e-3 | 300 | 236 s | 8.05->3.04 | 0.106 |
| F | d128 batch64 lr3e-3 | 250 | 519 s | 7.59->2.82 | 0.144 |

Answer-only masking beat all-token masking at d64 (TF16 0.056 vs
0.025), so the main run kept answer masking. Widths 64->256 barely
changed TF per step; step cost was overhead/load dominated.

## Shift and reverse arms (screening runs, same config, 250 steps each)

The content-copy arm above is the only arm trained long (1250 steps).
The other three arms ran 250 steps x batch 32 (8,000 documents) at the
identical config, because the 2300 s timeout plus load 45-52 made
matched 1250-step arms ~35 min each. These rows are therefore
screening rows, not matched-training comparisons; the gate verdict
does not depend on them (content copy32 = 0.00 already fails the
>= 0.80 clause, and shift exact is bounded below by 0).

| arm (250 steps) | task | exact 8/16/32 (n=200) | TF 8/16/32 | wall |
|---|---|---|---|---|
| shift, cells128 | copy | 0 / 0 / 0 | 0.311 / 0.059 / 0.155 | 503 s |
| content, cells128 | reverse | 0 / 0 / 0 | 0.258 / 0.175 / 0.109 | 265 s |
| shift, cells128 | reverse | 0 / 0 / 0 | 0.246 / 0.190 / 0.122 | 240 s |

Reverse32 exact = 0/200 in both modes (reported as instructed; neither
mode learned reverse at this scale/budget). Content-reverse ablation:
TF 0.258/0.175/0.109 -> 0.244/0.165/0.113, exact stays 0/0/0, i.e. at
250 steps the read is barely used for reverse (same pattern as the
full-scale proto, where reverse also barely used the read).

Screening-arm counters (training totals, fresh-counter probes match):
shift arms fire tape_write = tape_read = 250 over 250 steps (1 per
pass per forward) and tape_content_reads = 0; probes give 1/1/0 at
every length. Content reverse: 11,688 content reads over training,
exactly (passes-1) x sum of batch widths; probes 27/43/75 at
lengths 8/16/32, all matching expected = width. No clamp raises
(max width 75 < cells 128).

## What this does and does not show

- The integrated path works mechanically: shared bank per sequence,
  causal content reads, per-token counters exact, seq>cells refusal
  not triggered at cells=128, gradients reach tape `key`/`add`
  (pre-existing unit tests), read is load-bearing for TF accuracy.
- It does **not** show in-distribution learning at tiny scale within
  budget: 40k documents (1250x32) at d128 leave TF32 at 0.126 and
  exact32 at 0. The full-scale proto needed 5000 steps x batch 8
  (40k docs) at 3L/768 to reach TF 0.999; at d128 the per-document
  learning rate is far slower, and the 30-min CPU budget under load
  45-52 does not buy enough steps. This is an optimisation/scale
  result, not evidence the tape read is disconnected (ablation
  drops TF at every length).
- No src bug was found that blocks learning, so no src fix was made.
  Probe A's newline collapse at 200 steps is ordinary undertraining
  (verified by inspecting argmax predictions), not an indexing bug:
  TF indices were checked against `doc_ids` alignment.

## Commands

All from `/home/sehaxe/dormouse2/train`, CPU (`CUDA_VISIBLE_DEVICES=""`):

```
# main arm (timed out at 2300 s, last ckpt step 1250; eval1250.json beside it)
.venv/bin/python tools/tape_inmodel.py --mode content --task copy --steps 2500 --batch 32 --lr 2e-3 --threads 2 --d-model 128 --n-heads 4 --n-kv-heads 2 --head-dim 32 --d-ffn 512 --layers 3 --passes 2 --same-length-batches --probe-every 250 --stop-probe-tf 0.99 --eval-n 200 --eval-batch 16 --eval-lengths 8,16,32 --ablate --out runs/tape_inmodel/content_copy_main
.venv/bin/python /tmp/opencode/eval_ckpt.py runs/tape_inmodel/content_copy_main/ckpt.pt runs/tape_inmodel/content_copy_main/eval1250.json
.venv/bin/python tools/tape_inmodel.py --mode shift --task copy --steps 250 --batch 32 --lr 2e-3 --threads 2 --d-model 128 --n-heads 4 --n-kv-heads 2 --head-dim 32 --d-ffn 512 --layers 3 --passes 2 --same-length-batches --probe-every 250 --eval-n 200 --eval-batch 16 --eval-lengths 8,16,32 --out runs/tape_inmodel/shift_copy_screen250
.venv/bin/python tools/tape_inmodel.py --mode content --task reverse --steps 250 --batch 32 --lr 2e-3 --threads 2 --d-model 128 --n-heads 4 --n-kv-heads 2 --head-dim 32 --d-ffn 512 --layers 3 --passes 2 --same-length-batches --probe-every 250 --eval-n 200 --eval-batch 16 --eval-lengths 8,16,32 --ablate --out runs/tape_inmodel/content_reverse_screen250
.venv/bin/python tools/tape_inmodel.py --mode shift --task reverse --steps 250 --batch 32 --lr 2e-3 --threads 2 --d-model 128 --n-heads 4 --n-kv-heads 2 --head-dim 32 --d-ffn 512 --layers 3 --passes 2 --same-length-batches --probe-every 250 --eval-n 200 --eval-batch 16 --eval-lengths 8,16,32 --out runs/tape_inmodel/shift_reverse_screen250
```

Files changed: `tools/tape_inmodel.py` (new), this report (new),
run outputs under `runs/tape_inmodel/` (ignored). No src edits, no commit.

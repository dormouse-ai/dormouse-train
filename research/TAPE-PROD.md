# Production content tape at scale: learned in-distribution, not content-specific on copy

2026-12-12. GPU1 only (RTX 5060 Ti, `CUDA_VISIBLE_DEVICES=1`), free at every
check (27 MiB idle), no Unknown errors, GPU0 never touched. No commit, no src
edits. Harness `tools/tape_inmodel.py` as-is (no extension needed: every knob
was already a CLI flag); production `Tape` / `loops.apply_tape` /
`DormouseModel` via direct `train_step` loop. Runs: `runs/tape_prod/`
(logs in `runs/tape_prod/logs/`).

## Config (tape_visible GPU protocol, matched)

3L/d768 builder values (layers 3, d_model 768, heads 12, kv 4, head_dim 64,
ffn 3072, vocab 257, rope), passes 2, unit read, lr 3e-4 prod optimizer
(wsd warmup 3%, stable 0.8, min_ratio 0.05), batch 8, 5000 steps, seed 7,
train lengths 4-32 sampled per document, all-token mask (matches
`depth_reason.train_batch`), tape_cells 160 both arms, content arm
`tape_address_mode="content"`, shift arm identical except address mode.
27,928,342 params/arm. One deviation forced by production validation:
seq_len 160, not the builder's 384, because `config_validate` requires
`tape_cells >= seq_len` for content mode (160 cells is the specified bank).
Max sequence width in any train/eval doc is 139, so nothing truncates and
the clamp in `write_sequential` never binds. Supervised tokens identical
across arms within task (copy 1,760,232; reverse 1,880,438).

## Exact match (n=200, greedy) and teacher-forced target accuracy

| arm | task | exact 16/32/64 | TF 16/32/64 |
|---|---|---|---|
| content 160 | copy | 196/197/0 | 0.9988/0.9994/0.7378 |
| shift 160 | copy | 199/197/0 | 0.9997/0.9995/0.6798 |
| content 160 | reverse | 200/200/0 | 1.000/1.000/0.1619 |
| shift 160 | reverse | 3/9/0 | 0.9384/0.9702/0.2453 |

64 is extrapolation (train max 32): exact 0/200 for every arm and task.
Content TF at 64 is above shift on copy (+0.058) and below shift on reverse
(-0.083); neither converts to exact match.

## Ablation (zero content read at eval, content arms)

| arm | exact ablated 16/32/64 | TF ablated 16/32/64 |
|---|---|---|
| content copy | 197/196/0 (was 196/197/0) | 0.9991/0.9992/0.7324 (was 0.9988/0.9994/0.7378) |
| content reverse | 161/122/0 (was 200/200/0) | 0.9834/0.9819/0.1106 (was 1.000/1.000/0.1619) |

Copy: ablation is a no-op (exact even ticks up 196->197 at 16). Attention
carries copy; the read is not causally used there. Reverse: exact drops
39 pts at 16 and 78 pts at 32, TF drops ~0.02 in-distribution and 0.05 at
64; the read is used but not solely load-bearing (122/200 survives without
it at 32).

## Counters

Content arms: training `tape_content_reads` equals expected
(passes-1) x sum of widths exactly (copy 332,788; reverse 347,048), and
fresh-counter probes grow with length as required: copy 40/72/136,
reverse 43/75/139 at 16/32/64, every probe matching expected = width.
Shift arms: `tape_content_reads` = 0, tape_read/write = 1 per pass
(5000 per run), probes 0/0. Grad norms healthy in all arms (0.85-1.58 at
step 5000); loss fell from ~6.3 to ~1.4 in every arm. No clamp raises, no
integration bug: the production path trains, counts, and reads as built.

## Verdict against the stated gates

- Gate 1 (content copy16 >= 170 AND >= shift + 30 pts): **fails**. 196
  clears 170 but shift copy16 is 199, so content is 3 docs *below* shift.
- Gate 2 (content ~ shift but ablation collapses -> used but redundant):
  **half-true, split by task**. Copy fits the tie (196 vs 199) but the
  ablation does not collapse at all, which is stronger than gate 2: on
  copy the production read is simply not used. Reverse does not fit the
  tie premise (200 vs 3).
- Gate 3 (neither learns copy16 -> bug hunt): **not triggered**. Both arms
  learn copy16/32. No src fix made.

Bottom line: the production content tape **does learn copy and reverse
in-distribution at full scale** (exact16/32 >= 196/200 in both content
arms, counters exact, ablation moves reverse). What is **not proven** is
content-specific advantage on copy: the shift control ties it, and zeroing
the read changes nothing. The one content-specific exact-match effect is
reverse (200/200 vs shift 3/9), but the shift-reverse arm pairs that exact
collapse with TF 0.938/0.970, i.e. greedy-decoding cascade on a single seed;
the earlier proto stock arm (64 cells/position, lengths 4-32) reached
197/193 exact on reverse, so this arm difference is confounded by seed and
cell count and should not be read as a clean content-vs-shift win without
a second seed. Extrapolation to 64 fails on exact for every arm.

Wall (train / total incl. evals+ablation): content copy 373 s / 448 s,
shift copy 605 s / 684 s, content reverse 456 s / 514 s, shift reverse
416 s / 453 s. Device: GPU1 RTX 5060 Ti for all runs (recorded in each
metrics.json). A 30-step smoke preceded the arms (loss 6.29 -> 2.99,
counters exact).

## Commands

All from `/home/sehaxe/dormouse2/train`, `CUDA_VISIBLE_DEVICES=1`:

```
.venv/bin/python tools/tape_inmodel.py --mode content --task copy --steps 5000 --batch 8 --lr 3e-4 --optimizer prod --mask all --device cuda --threads 4 --seed 7 --d-model 768 --n-heads 12 --n-kv-heads 4 --head-dim 64 --d-ffn 3072 --layers 3 --passes 2 --seq-len 160 --cells 160 --tape-read-mode unit --train-low 4 --train-high 32 --eval-n 200 --eval-batch 16 --eval-lengths 16,32,64 --probe-every 500 --ablate --out runs/tape_prod/content_copy
.venv/bin/python tools/tape_inmodel.py --mode shift --task copy --steps 5000 --batch 8 --lr 3e-4 --optimizer prod --mask all --device cuda --threads 4 --seed 7 --d-model 768 --n-heads 12 --n-kv-heads 4 --head-dim 64 --d-ffn 3072 --layers 3 --passes 2 --seq-len 160 --cells 160 --tape-read-mode unit --train-low 4 --train-high 32 --eval-n 200 --eval-batch 16 --eval-lengths 16,32,64 --probe-every 500 --out runs/tape_prod/shift_copy
.venv/bin/python tools/tape_inmodel.py --mode content --task reverse --steps 5000 --batch 8 --lr 3e-4 --optimizer prod --mask all --device cuda --threads 4 --seed 7 --d-model 768 --n-heads 12 --n-kv-heads 4 --head-dim 64 --d-ffn 3072 --layers 3 --passes 2 --seq-len 160 --cells 160 --tape-read-mode unit --train-low 4 --train-high 32 --eval-n 200 --eval-batch 16 --eval-lengths 16,32,64 --probe-every 500 --ablate --out runs/tape_prod/content_reverse
.venv/bin/python tools/tape_inmodel.py --mode shift --task reverse --steps 5000 --batch 8 --lr 3e-4 --optimizer prod --mask all --device cuda --threads 4 --seed 7 --d-model 768 --n-heads 12 --n-kv-heads 4 --head-dim 64 --d-ffn 3072 --layers 3 --passes 2 --seq-len 160 --cells 160 --tape-read-mode unit --train-low 4 --train-high 32 --eval-n 200 --eval-batch 16 --eval-lengths 16,32,64 --probe-every 500 --out runs/tape_prod/shift_reverse
```

Files changed: `research/TAPE-PROD.md` (new), run outputs under
`runs/tape_prod/` (ignored). No src edits, no commit.

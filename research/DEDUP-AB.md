# Dedup A/B: does exact+MinHash dedup improve BPB per token on hard15?

Date: 2026-12-12. Screening horizon: 800 steps, single seed (7), per arm.
No commit. GPU1 only (`CUDA_VISIBLE_DEVICES=1`, RTX 5060 Ti).

## Question and pre-declared gates

EFFICIENCY-BUDGET.md banked the dedup multiplier at x1.0 and flagged an
unverified x1.52 claim (no primary artifact in repo). Named falsification
test: dedup on/off 800-step A/B at fixed tokens.

- DEDUP BPB@800 <= RAW - 0.01: multiplier real (quantify tokens-to-equal-BPB
  if interpolable, else delta only).
- |delta| <= 0.01: no measurable gain at 800 steps on this corpus.
- DEDUP worse by > 0.01: dedup hurts (name cause candidates from stats).

## Data arms (same source stream, equal token count)

Source: `/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e/data-token-hard15/train.bin`
(2,000,767,675 tokens per manifest; upstream-deduped sources: FineWeb-Edu-dedup
family, `bigcode/the-stack-dedup`, DCLM, Nemotron-CC-Math, Wikipedia, SmolLM).
Heldout for both arms: `data-token-hard15/heldout.bin` (3,141,973 tokens).

Unit: the token bin carries no doc separator (`</s>` id 2 absent in the first
10M tokens), so the stream was cut into 1024-token chunks. Both arms are
6,553,600 tokens = 800 steps x 8192 tokens/step, as uint16 bins:

- RAW (`data-dedup-ab/raw/train.bin`): first 6400 chunks verbatim.
- DEDUP (`data-dedup-ab/dedup/train.bin`): same stream scanned from chunk 0
  through (a) exact sha256 of whitespace-normalized lowercase decoded text and
  (b) the repo `MinHashDeduper` (`src/dormouse_train/data/minhash.py`, defaults:
  9-char shingles, 64 permutations, bands=8 x rows=8, ~0.8 Jaccard inflection,
  20k-char cap), seeded first with all 3068 heldout chunks. Kept chunks copied
  as original token ids (no re-encode). Builder:
  `/tmp/opencode/dedup-ab/build_arms.py`; stats: `data-dedup-ab/stats.json`.

Dedup outcome (the pool multiplier is itself a result):

- Scanned 6453 chunks (6,607,872 tokens) to fill 6400 kept chunks.
  Pool multiplier needed: x1.0083 (scanned / raw), not ~x1.5.
- Exact duplicates: 0. Near duplicates (MinHash): 53 chunks (0.82% of scanned).
- Keep rate 99.18%. DEDUP differs from RAW in 53 of 6400 chunks (0.83% of
  tokens replaced by later chunks; chunk content elsewhere identical, shifted
  by at most 53 chunks after drop points).
- Cross-check that chunking does not miss a large repeated mass: sampled
  50-gram duplicate density 0.52% over the arm span (1068/204799 samples,
  stride 32) and 0.16% over a 26.2M-token span (stride 128). Limitation: a
  repeated short doc crossing chunk boundaries at a different offset is not
  caught by either test; the 50-gram rate bounds its size in this stream.

## Training protocol (identical both arms)

Configs `configs/dedup_raw.toml` / `configs/dedup_dedup.toml`:
`configs/train138m.toml` verbatim (191M: 12 layers, d_model 768, seq 2048,
ternary body, nvfp4, `lr=1e-5` WSD, seed 7, batch 1 x pack_docs 4 = 8192
tok/step, `cuda_graph=true` both arms) except `data.train`, `train.out`, and
`eval_batches` 8 -> 32 (paired heldout-noise cut; 32 x 2048 = 65,568 tokens
per eval). Run: `--steps 800`, `eval_every=200`.

Pairing: `TokenBin.batch` starts are `default_rng([seed, step])` over the file
length, so equal-length arm files get identical window starts; heldout eval
tiles the same sequential windows both arms (`eval/bpb.py:76`). Only data
content differs. Reported BPB is the journal `bpb` field (live weights;
`bpb_avg` is the weight-averaged copy and is listed only as a check).

## Results (live-weight heldout BPB)

| eval done | RAW | DEDUP | delta (DEDUP-RAW) |
|---:|---:|---:|---:|
| 200 | 2.9505 | 2.9725 | +0.0221 |
| 400 | 2.6494 | 3.1609 | +0.5115 |
| 600 | 2.5905 | 2.4924 | -0.0980 |
| 800 | 2.2688 | 2.6149 | +0.3460 |

`bpb_avg`@800: RAW 2.5211, DEDUP 3.1489 (same direction).
Train loss, mean per 100-step block: RAW ends 6.75, 6.31 (blocks 600-700,
700-800); DEDUP tracks RAW through step 600 (7.02) then worsens to 8.40, 7.95.

Throughput (GPU1 labelled): RAW solo median 15,183 tok/s (step-time span
500 s; wall 21:35:48-21:45:44 incl. startup). DEDUP median 7,225 tok/s
(wall 21:45:53-22:05:08): from about step 100 the arm shared GPU1 with
`probe_ctrl_seed8` (pid 166242, 1600 steps), halving tok/s. Sharing states
the confound; graph replay is deterministic, so sharing alone should not
change the math, but the arm was not solo.

Solo rerun of the DEDUP arm was attempted 22:12 and failed at startup:
`flash_linear_attention` was removed from the shared venv between 22:05 and
22:12 (dist-info only remains; the completed arms ran the FLA KDA path). The
eager fallback (`DORMOUSE_KDA_FLA=0`) then failed on a `nan_guard` TypeError
in `trainer.py`, which currently carries a 1311-line uncommitted rewrite by
other sessions. No shared venv/src mutation was made to force a rerun.

GPU discipline: ctrl rerun pid 127728 held GPU1 until 21:35 (polled every
~55 s, never killed); RAW started only after free/stable verified
(30 MiB, 0% util, no compute apps). Sequential use throughout.

## Verdict

Face-value gate: DEDUP worse at 800 by +0.346 BPB (branch 3 territory), but
the stats exclude the named mechanism: keep rate is 99.2%, so over-filtering
diversity loss cannot explain it, and the arms differ in only 0.83% of tokens,
too small to attribute a +0.35 BPB gap to content. The curves cross (@600
DEDUP better by 0.098) and within-run eval swings are the same order (RAW
600->800: -0.32), so tokens-to-equal-BPB is not interpolable; delta only.
Cause candidates, in order: (1) single-seed trajectory instability at this
LR/horizon dominates any content effect; (2) GPU sharing during the DEDUP arm
(protocol confound, tok/s halved); (3) a residual chance the 53 replacement
chunks are worse, unresolvable at n=1 seed.

Decisive part, independent of the noisy BPB delta: on this corpus the
duplicate mass is 0.8% of tokens and the pool needed to fill a fixed budget
after dedup is x1.008. Removing 0.8% duplicates cannot yield x1.3-1.52
effective tokens. The unverified x1.52 dedup claim is not supported for the
hard15 token stream; banked multiplier stays x1.0. Scope: additional
exact+MinHash pass over an already upstream-deduped corpus, 800-step
screening, single seed. This does not measure dedup benefit on a raw
undeduped pool (e.g. the BEST-DATA build, where cross-source duplicates are
expected); there the pool multiplier must be measured at build time, and if
it comes out near x1.0 the same conclusion follows before any training.

## Commands

```
cd /home/sehaxe/dormouse2/train
.venv/bin/python /tmp/opencode/dedup-ab/build_arms.py   # CPU, 130 s, stats.json
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m dormouse_train.cli train --config configs/dedup_raw.toml --steps 800
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m dormouse_train.cli train --config configs/dedup_dedup.toml --steps 800
```

Journals: `runs/dedup-ab/raw800/run.jsonl`, `runs/dedup-ab/dedup800/run.jsonl`
(shared-GPU arm; `runs/dedup-ab/dedup800_solo/` holds only the failed rerun's
start rows).

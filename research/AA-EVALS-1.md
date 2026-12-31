# AA-EVALS-1: first public AA-component proxy evals on sft_posttrain_full_r2

Date: 2026-12-12. Label: **PROXY** — MMLU-Pro and GPQA Diamond are legacy AA
evaluations contributing **0 AA Index v5 points** (AA15 §5.1, §5.3); ARC likewise.
These are health proxies, never index components. No commit, no src edits.

Checkpoint: `runs/sft_posttrain_full_r2/ckpt.pt` (step 3584) with
`configs/sft_posttrain_full.toml` (d=768, L=12, vocab 32773, 193.5M).
Load via canonical `dormouse_train.train.checkpoint.load`:
`strict-load report: missing=0 unexpected=0`, 398 param tensors, all
`torch.float32`, code drift accepted (checkpoint head f9c22f5, dirty tree).
fix3 secondary run: **not run** (no GPU window; see below).

## Harness

Existing `tools/eval_ckpt.py` checked: logprob option-text scoring over cached
MMLU (4-option) / ARC-Easy slices only — no MMLU-Pro (3–10 options) or GPQA.
`tools/antihalluc_gate.py` needs a predictions file; none exists. New minimal
script `tools/eval_mc.py` reuses eval_ckpt's protocol exactly (prompt
`Question: ...\nAnswer:`, each option scored as a text continuation, batch 1,
one forward per option, pad to multiple of 64) + `checkpoint.load` strict
report. `--benchmark {mmlu-pro,arc-challenge}`. Unsupported by construction:
no letter prediction, options not listed in the prompt.

## Results

| eval | dataset (revision, licence) | access | N | accuracy | chance | verdict |
|---|---|---|---:|---:|---:|---|
| MMLU-Pro | `TIGER-Lab/MMLU-Pro` sha `b189ec765aa7ed75c8acfea42df31fdae71f97be`, MIT, gated=false | downloaded OK (test 12,032) | 500 planned (stratified ∝ category, seed 0) | — | per-item 1/n_options (pool: 10-opt 9,981; 3–9 the rest) | **BLOCKED: no qualifying GPU** |
| GPQA Diamond | `Idavidrein/gpqa` sha `83022cefff930aea54f654c0b282e74b9eeda5c6`, cc-by-4.0, gated=auto | **HTTP/2 401** on unauthenticated `resolve/main/gpqa_diamond.csv` | 198 gated | — | 25% (4-opt) | **BLOCKED verbatim: `HTTP/2 401`** (no token; credentials not hunted) |
| ARC-Challenge | `allenai/ai2_arc` sha `210d026faf9955653af8916fad021475a3f00453`, cc-by-sa-4.0, gated=false | public | 500 planned | — | per-item 1/n_options (4-opt ⇒ ~25%) | **NOT RUN** (priority 3, no GPU window) |

Prior repo context: ARC-Easy 24.0% = chance on an older ckpt (`NUMBERS.md:24`).

MMLU-Pro GPU attempt (2026-12-12 ~21:47 local): GPU1 had just freed
(30 MiB used) after `dedup_raw` finished; launch pinned
`CUDA_VISIBLE_DEVICES=1`. Load succeeded (strict 0/0 above), first forward hit
`torch.OutOfMemoryError: CUDA out of memory... GPU 0 has a total capacity of
15.54 GiB of which 20.06 MiB is free. Process 163540 has 4.55 GiB... Process
164185 has 4.70 GiB... Process 164687 has 3.69 GiB` — new jobs took GPU1
between the poll and the forward. Thereafter GPU1 stayed ≥8.4 GiB "others"
(`dedup_dedup` training + profiler + successor trainings); GPU0 held
vision_smoke throughout (~15.3/16.3 GiB, never ≥8 GiB free). Per brief
(shared-light runs are not score-claimable), no shared run was made and
nothing was killed. CPU fallback probed and abandoned: no 50-item progress
print in ~8 min of scoring (>9 s/item ⇒ n=500 infeasible in the 60-min cap);
probe killed by me, its own process only.

Precision (for the rerun): checkpoint fp32 params forwarded as-is on CUDA,
no autocast in the harness; device line and param dtypes printed by the
script. No score was produced this session, so no precision claim is made.

## Exact rerun commands

```
CUDA_VISIBLE_DEVICES=1 .venv/bin/python tools/eval_mc.py \
  --ckpt runs/sft_posttrain_full_r2/ckpt.pt \
  --config configs/sft_posttrain_full.toml \
  --benchmark mmlu-pro --n 500 --seed 0 --device cuda \
  --out /tmp/mmlu_pro_full_r2.json
CUDA_VISIBLE_DEVICES=1 .venv/bin/python tools/eval_mc.py \
  --ckpt runs/sft_posttrain_full_r2/ckpt.pt \
  --config configs/sft_posttrain_full.toml \
  --benchmark arc-challenge --n 500 --seed 0 --device cuda \
  --out /tmp/arc_challenge_full_r2.json
```

GPQA needs an HF token with the `Idavidrein/gpqa` gated agreement accepted,
then the same script pattern with a gpqa loader (4 options, `answer` letter).

## Next eval to add

1. GPQA Diamond (198 items, gated-auto) once a token with agreement exists —
   smallest-N, highest signal per minute.
2. ARC-Challenge n=500 on the same harness (already coded, public).
3. fix3 secondary on the smallest public eval (ARC-Challenge n=100), labelled
   secondary. Then AA15 §5.3's minimum set (Omniscience-public, HLE-Diamond
   gated, TB4.1 official) — none of which these proxies substitute for.

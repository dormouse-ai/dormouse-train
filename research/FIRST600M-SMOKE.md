# FIRST600M smoke: BLOCKED at launch (GPU1 never free), config ready to run

Date: 2026-12-12. No commit. GPU0 untouched. Nothing killed.

## Verdict

**BLOCKED, not failed.** Zero training steps ran: the trainer refused at the
GPU lock, both ≤10 min polls for a free GPU1 expired with the card occupied,
and the binding constraints for this task were poll ≤10 min, never kill, run
only on a verified free/stable GPU1. Every model gate (completes 1200 steps,
peak <14.5 GiB, tok/s ≥3,500, no divergence) is therefore **unevaluable**, not
failed. The config below is validated and ready; re-dispatch the launch
command at the end on a free GPU1.

## Shape (from research/STABLE-SCALE.md §2)

Ladder candidate: L18, d1536, d_ffn 6144, kv2, embed_rank 128, pattern
kda,kda,gqa, quoted 608,014,042 params. Meta-builds in the current tree
(`torch.device("meta")`, `DormouseModel`, CUDA hidden):

| variant | params |
|---|---:|
| dense FFN (`moe_experts=0`, one SwiGLU/block) | 608,014,030 |
| train138m twin-FFN scaling (`moe_experts=1, moe_shared=1`, d_ffn 6144) | 1,117,649,682 |

Built shape uses the dense variant: 608,014,030 is the quoted 608,014,042
minus 12 params (-0.000002%, inside ±0.5%). The accounting script
(`tools/stable_scale_check.py` `section_accounting`) builds the candidate
with `moe_experts=0`, and STABLE-SCALE §3 axis 6 / §6 checklist prescribe
"router: none (dense FFN)" for this rung. FFN actually built: dense SwiGLU
(`model/block.py` non-MoE branch); no MoE fastpath applies. Period pattern
from `configs/train138m.toml` kept: kda,kda,gqa ×18 = 12 KDA + 6 GQA.

## Config: configs/first600m_smoke.toml

Base: `configs/train138m.toml` verbatim except:

- Shape above (L18/d1536/heads24/d_ffn6144); everything else recipe-identical.
- `lr = 5e-6`: half the train138m 1e-5. STABLE-SCALE §4 muP table prescribes
  ×(768/d)=×0.5 at d1536 for Adam embed/hidden groups; applied as the single
  global scalar (doc's ×1 vector subgroup is the known compromise; the slope
  is the provisional table, not the unfitted §5 sweep, stated in-file).
  Schedule otherwise identical: wsd, warmup 0.02, min_lr_ratio 0.1. With the
  1200-step budget, warmup = 24 steps and decay lands in the last 10% — the BPB
  trajectory is NOT schedule-comparable to the train138m journal (total
  280,761 steps there), only step-number comparable.
- `lowbit_backward = "dw"`: absent in train138m (default `"off"` in
  `config.py:79`); set per task. dx/both stay off: `config_validate.py:105`
  refuses them under `cuda_graph=true` (kept). `lowbit_mode="nvfp4"` as
  train138m. `optimizer="adamw8bit"` as train138m (fused launches are the
  engine's auto path; the journal start row records `optimizer_engine`).
- `tokens = 9,830,400` (1200 × 8192: batch 1 × pack_docs 4 × seq 2048, as
  train138m); launch also passes `--steps 1200`.
- `ckpt_every = 600`: saves at step 600 and at final step only, one
  `ckpt.pt` overwritten via temp+replace (no `ckpt_stepN` copies;
  `DORMOUSE_CKPT_COPY` unset at launch). Expected file ≈6 B/param ≈3.6 GB;
  final-save transient ≈2 files ≈7.3 GB against 8.3 GB free at stop time.
- `max_file_mb = 0.0` (disabled): train138m's 90 MB cap refuses wider models
  (STABLE-SCALE §5 note).
- `moe_experts = 0` explicit; moe_shared/topk/dispatch omitted (inert).

Validation: `python -m dormouse_train.cli plan --config
configs/first600m_smoke.toml` exit 0 (full config dump, 2026-12-12 21:38).

## Data (verified on disk before config)

hard15 as in train138m config, present on /mnt volume:

- train: `/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e/data-token-hard15/train.bin`,
  4,000,000,000 B uint16 = 2,000,000,000 tokens (manifest declares
  2,000,767,675; file is the round 2.0B).
- heldout: same dir `heldout.bin`, 6,283,946 B = 3,141,973 tokens.
- tokenizer: shipped `tokenizer32k.json` (2,721,616 B), per task; the 64k
  re-encode remains a separate gate and was not mixed in. Fallback
  `data-pretrain-bound/` was not needed (its heldout is 0 B besides).

## GPU1 timeline (all +03, 2026-12-12; GPU0 never used)

1. 21:36 first poll: GPU1 held by pid 151665
   (`train --config configs/dedup_raw.toml --steps 800`, out
   `runs/dedup-ab/raw800`). Polled without killing; it exited 21:45:53.
   GPU1 then verified free/stable: 30 MiB used, 0% util, no compute apps,
   no handle errors. Disk then 8.3 GB free (dedup ckpt 1.1 GB).
2. 21:46 launch (below) refused immediately by the trainer's GPU lock
   (`train/gpulock.py`): "the card is held by pid 163540, claimed 17s ago".
   Another worker claimed GPU1 in the seconds between the dedup exit and
   my launch. No journal, no steps, no `runs/first600m_smoke/` created.
3. Second poll 21:47:27-21:57:09 (≤10 min): GPU1 compute apps never empty.
   Tenants seen, none killed by me:
   - pid 163540, lock holder: `configs/dedup_dedup.toml --steps 800`
     (`runs/dedup-ab/dedup800`); step 519/800 at 21:57:57, step_s 1.21
     under sharing (est. done ~22:04).
   - pid 164185: `probe_ctrl_clip8.toml --steps 1600`; exited ~21:49
     (journal last step 99).
   - pid 166242: `probe_ctrl_seed8.toml --steps 1600`, chained in 21:49:28;
     still running at poll end (est. ~22:18 at step_s ≈1.1).
   - pid 164687: `profile_stack.py ... dw8192_eager_gpu1 4 12`;
     exited ~21:57.
   No `DORMOUSE_ALLOW_SHARED` in any tenant env: they raced the lock.
   My sampler died with the refused launch (csv frozen 21:46:25, 235 B);
   the holder file still names 163540, untouched by me.

## Measures attempted

None: tok/s median, peak VRAM (torch + nvidia-smi), BPB@200/400/800/1200,
rolling-20 loss jumps and grad norms all require steps that never ran.
Prior expectation for peak (doc estimate, not a measurement):
SCALING-LADDER §3 puts a 600M as-configured run at 6.09 GiB peak
(8 B/param incl. bf16 EMA shadow + 1.62 GiB overhead) — inside the
14.5 GiB gate with margin, to be confirmed by the journal's `peak_gib`.

## 191M reference (for the re-run's comparison table)

Scorer: hard15 heldout, `eval_batches=8`, journal eval rows
(`loss` nats → BPB = loss/(3.63578·ln2); rows land at step+199 cadence),
from `runs/train138m/run.jsonl`, steps ≤1200 slice:

| eval step | loss (nats) | BPB |
|---:|---:|---:|
| 199 | 9.046875 | 3.589844 |
| 399 | 8.441406 | 3.349591 |
| 599 | 7.640625 | 3.031837 |
| 799 | 7.191406 | 2.853585 |
| 999 | 7.042969 | 2.794684 |
| 1199 | 6.539062 | 2.594732 |

Caveat: that journal's schedule total was 280,761 steps (lr still in warmup
ramp at step 1200), vs 1200 for this smoke; same-step BPB comparison is
descriptive only.

## Extrapolations (ESTIMATE — doc priors, no smoke measurement exists)

Because no tok/s was measured, these use SCALING-LADDER priors only
(29.10 TFLOP/s effective at 191M on the GPU0-class anchor; GPU1 anchor
48.8 vs GPU0 94.8 TFLOP/s matmul). Recompute from the real median tok/s
when the run happens: hours = 12e9 / tok_s / 3600.

| device | basis | tok/s | 12B tokens (Chinchilla 20×608M) |
|---|---|---:|---:|
| GPU0 5070 Ti | prior 29.10 TFLOP/s eff ÷ 6N | 7,977 | 417.9 h (17.4 d) |
| GPU1 5060 Ti | GPU0 × 48.8/94.8 (anchor ratio) | 4,106 | 811.8 h (33.8 d) |
| rented H100, ASSUMED | 989 TFLOP/s BF16 peak × GPU1-prior achieved fraction 0.307 | 83,218 | 40.1 h (1.7 d) |

H100 row assumptions, all load-bearing: SXM H100 BF16 dense peak 989
TFLOP/s; this stack sustains the same fraction of peak there as the GPU1
prior implies; same 8192 tok/step geometry, grad checkpointing and graph
capture legal on that card/driver. Treat as order-of-magnitude only.

## Re-run command (GPU1 free, verified empty first)

```bash
cd /home/sehaxe/dormouse2/train
nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader   # must print nothing
env -u DORMOUSE_CKPT_COPY CUDA_VISIBLE_DEVICES=1 \
  .venv/bin/python -m dormouse_train.cli train \
  --config configs/first600m_smoke.toml --steps 1200
```

Sample `nvidia-smi -i 1` memory/util every 2 s alongside for the sampled
peak (the previous sampler script is in shell history of this session;
journal eval rows also carry torch `peak_gib`). Budget ≈35-50 min clean
(est. 4.1k tok/s prior → 1200×8192/4106 ≈40 min + evals/saves), disk
8.3 GB free at stop time — watch the step-1200 save transient.

Files left by this attempt: `configs/first600m_smoke.toml` (new),
this report (new). No journal, no checkpoint, no other tree changes,
no commit.

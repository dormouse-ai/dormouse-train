# EXP-SURPRISEPATCH-S2: isoFLOPs screen of SurprisePatch in v3 650M

Date 2026-12-22. Worktree `/home/sehaxe/dormouse2/wt-byte`, branch `v3-byte` from `ed9e76d`, uncommitted.

## Verdict

**S2 FAIL (kill v3 patcher, no Stage 3).**
Primary gate byte BPB **3.8737** vs threshold **3.5683** (AttnRes 3.4683 + 0.10): **+0.3054 BPB miss**.
Speed gate also fails: **0.996x** BPE bytes/s (need >=1.10x) and **1.63x** s/step (need <=1.20x).
Passes only peak (11.32 GiB <= 14.5), no NaN, counters, final mean T 4.5019 in [3.3, 6.0].
Compared to plain P1 3.8689 the byte model is +0.0048 BPB; vs P1+AttnRes 3.4683 it is +0.4054 BPB.

## Run configuration

- Config `configs/byte_s2_patch_accum4.toml`: 15L, d_model=1280, 20 heads, d_ffn=5120,
  10 KDA + 5 GQA, AttnRes P1, ternary_native, nvfp4, hi_precision_blocks=1, factor_bits=2,
  bf16 shadow, adamw8bit, grad_checkpoint, batch 1, seq_len 2048, **accum 4** = 8192 patch
  positions per optimizer step, 4000 steps = **32.77M positions**, seed 7, lr 5e-6, wsd.
- Params 658,847,119 (trunk+norm 645,279,759 + AttnRes 9,908,480 + patcher 3,658,880).
- T schedule 24 -> 4.5 compressed over 4000 steps (5% at 24, 15% log-linear, 80% at 4.5);
  window margin 1.05, capped at 2048 patches per micro-batch.
- Train: `train/data-bytes-v3/train.bytes`. Eval: `agentic-special-heldout.bytes`,
  64 windows x 9677 B, **590,071 scored bytes** (exact denominator from journal), T=4.5.
- No checkpoint (`DORMOUSE_SKIP_CKPT=1`), no git commit. Full run wall 8950 s (2.49 GPU-h);
  plus 20-step fit test ~0.1 h. Total S2 GPU spend ~2.6 h, under 8 h cap.
- Why accum 4: single forward seq_len=8192 OOM at 14.37 GiB allocated on T=24 in the trunk
  (`loops.py` `_rms`); seq_len=2048 + accum 4 peak 11.32 GiB.

## Gate table

| gate | measured | pass |
|---|---|---|
| byte BPB <= 3.5683 | final eval **3.873742** (loss 2.685073 nats/byte, 590,071 B) | **no** |
| T final in [3.3, 6.0] | final eval mean_T **4.5019**; final step 4.4604/4.5; 61 distinct lengths, min 1 max 64 | yes |
| first-byte-only control, no tie within 0.02 | **not run** (arm killed on BPB; `patcher_first_byte_only` field wired) | not run |
| peak <= 14.5 GiB | **11.32 GiB** | yes |
| no NaN | 4000/4000 optim steps, all boundary losses finite, nan_check 4000 | yes |
| counters fwd+bwd > 0 | enc 225,273,116 / 57,669,917,696; boundary 225,273,116 / 225,273,116; decoder 1,439,836,327 / 370,037,936,039; trunk 32,716,894 / 41,895,608,320; patched_bytes 225,273,116; mean_T 110,456,390 | yes |
| bytes/s >= 1.10x BPE | step 2.156 s, 38,708 B/step = **17,956 B/s**; spec a2 1.323 s/step at 23,854 B/step = 18,030 B/s -> **0.996x** | **no** |
| s/step <= 1.20x BPE | **1.63x** spec a2 1.323 s/step (mean step_s 2.213) | **no** |
| FLOPs matched within +/-2% | position count matched (8192/step); local module FLOPs not separately audited | partial |

Eval curve (BPB): 499: 5.1587, 999: 4.6722, 1499: 4.5163, 1999: 4.8920,
2499: 4.4634, 2999: 7.3889 (transient spike: step loss 14.60, grad_norm 25.4), 3499: 4.0114,
3999: **3.8737**. Training recovered after the 2999 spike; no NaN scrubs.

## Notes / mechanism observations

- Mean T calibration outliers: 33 steps >15% deviation during giant/anneal phase, and 10/3200
  steps after step 800 (max mean_T 6.29 at step 1448) because the rescale loop is capped at
  3 iterations; final eval 4.5019 and last-50 steps 4.34-4.66. Fix: iterate to 1% or bisect.
- Decoder bucketing by patch length (bounds 4/8/16/32/64) added before S2: avoids running
  P~2048 rows at max_len=64 when mean T=4.5. Prototype tests 7 + wiring tests 6 pass; ruff/mypy clean.
- The step-2999 spike suggests lr 5e-6 / bf16 shadow may be marginal for the patcher; not tuned here.

## Not done

- First-byte-only control arm (not run; S2 already killed on BPB).
- Seed 8.
- S2 curriculum A/B (constant T=4.5 vs giant->4.5).
- Paired BPE baseline re-score on identical byte windows; baseline numbers 3.4683/3.8689 and
  wall 1.323 s/step are reused from BYTE-PATCHER-SPEC, not re-measured here. Eval was on
  agentic-special-heldout.bytes (64 x 9677 B windows, 590,071 B scored), not the spec's
  16-window token-aligned ~95 KB screen, and not the 64-window eval-contract confirm.
- Local-module FLOPs audit and exact isoFLOPs +/-2% accounting.

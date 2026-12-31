# EXP-SURPRISEPATCH-S1: S1 smoke of SurprisePatch in v3 650M

Date 2026-12-21. Worktree `/home/sehaxe/dormouse2/wt-byte`, branch `v3-byte` from `ed9e76d`, uncommitted (git untouched).

## Verdict

**S1 PASS on every gate** (counters, no NaN, peak, mean T, non-degenerate boundary, tiny eval).
This is a wiring/mechanism smoke only: 30 steps from random init prove the byte patcher trains through the
650M-class trunk, not that byte BPB beats BPE. S2 isoFLOPs screen is not run.

## What was wired

- `config.py`: `ModelConfig.byte_patcher`, `patcher_target_T=4.5`, `patcher_start_T=24.0`, `patcher_max_patch_len=64`.
- `config_validate.py`: byte mode requires `vocab=257`, `data.kind=pretrain`, `data.dtype=uint8`, `embed_rank=0`,
  refuses `cuda_graph`, `sleep_chunks`, `loop_scan`, `format_rank`.
- `model/byte_patch.py` (prototype kept): `_LocalAttention` rewritten to blocked causal window attention
  (O(N*W) instead of O(N^2); adaptive block for decoder rows L<=window), added `target_T_at` and `byte_window_bytes`.
  Prototype full N^2 matrix would OOM at T=24 (41,779 bytes) and padded decoder rows to 256 (4 GiB softmax).
- `model/model.py`: `DormouseModel` builds `BytePatcher` when enabled and skips token table; `_hidden` split into
  `_hidden` + `_hidden_embedded` (token path unchanged); `byte_loss` / `byte_eval_batch`: raw bytes -> encoder ->
  boundary -> full-patch pool -> unchanged trunk (AttnRes P1) -> next-patch conditioned decoder CE + EOS aux +
  boundary BCE + local next-byte LM. Threshold rescaled up to 3 times so actual mean T is within 5% of target.
  `cut_probs`/BCE in fp32 (bf16 sigmoid collapsed to 0.5 at init and produced mean_T=61.8 vs target 6.5).
- `data/bytes.py`: `ByteBin` raw uint8 memmap windows, deterministic `(seed, step)` train windows and eval tiling.
- `train/wiring.py`: enables `patcher_enc/boundary/decoder/trunk_{fwd,bwd}`, `patcher_bytes` (`patched_bytes`),
  `patcher_mean_T` (`mean_T`); any zero counter raises `MissingReport`.
- `train/trainer.py`: byte loaders, per-step T schedule, byte eval, journal `patcher` / `patcher_eval` fields,
  `DORMOUSE_SKIP_CKPT=1` smoke escape (disk 3.5 GB free, no checkpoint written).
- `eval/bpb.py`: `byte_heldout_loss` returns exact nats sum, scored bytes, patch stats; BPB = nats/(ln2*bytes).
- `tests/test_byte_model.py`: 6 new tests (counters fwd+bwd, eval denominator, T schedule, config refusals,
  ByteBin, token path default). Existing 7 prototype tests pass.

## S1 run: `configs/byte_s1_smoke.toml`

650M-class trunk: 15L, d_model=1280, 20 heads, d_ffn=5120, 10 KDA + 5 GQA, AttnRes P1, ternary_native,
nvfp4, hi_precision_blocks=1, factor_bits=2, bf16 shadow, adamw8bit, grad_checkpoint. Total params
**658,847,119** (trunk+norm 645,279,759 + AttnRes 9,908,480 + patcher 3,658,880; no token table).
30 steps x batch 1, seq_len=2048 patch positions. T schedule 24 -> 4.5 compressed to the run
(5% at 24, 15% log-linear anneal, 80% at 4.5). Byte window = round(0.85*2048*T): 41,779 B at T=24,
7,834 B at T=4.5. Eval: 2 x 7,834 B windows from `eval-contract-heldout.bytes` = **15,668 scored bytes**.

### Gates

| gate | measured | pass |
|---|---|---|
| all counters fwd+bwd > 0 on step 1 (eval after step 0) | enc 41,779 / 10,695,424; boundary 41,779 / 41,779; decoder 115,712 / 29,737,984; trunk 1,807 / 2,375,680; patched_bytes 41,779; mean_T 23,121 (milli); nan_check 1; optim_steps 1 | yes |
| no NaN | 30/30 step losses finite, 17.623 -> 10.306; eval loss 5.588 -> 3.913; 30 optim steps | yes |
| peak <= 14.5 GiB | max **11.398 GiB** | yes |
| mean T within 15% of target | max abs deviation **4.4%** across 30 steps; step 0 23.121/24 (-3.7%), step 1 22.943/24 (-4.4%), final 4.510/4.5 (+0.2%); final eval 4.5101 | yes |
| non-degenerate boundary | per-step distinct lengths 38-64, min 1, max 64; final eval histogram 47 distinct lengths, 3,474 patches | yes |
| tiny eval | step 0 BPB 8.0617 -> step 29 **5.6456** on 15,668 scored bytes (loss 3.9132 nats/byte) | yes |

Speed: step 0 (T=24, 41,779 B) 4.12 s; steady T=4.5 (7,834 B, ~1,740 patches) **0.699 s/step** mean
(0.688 s last step, ~11.4 KB/s). Measured on a shared card; no speed claim, not paired/isoFLOPs.

## Tests / checks

`tests/test_byte_patch.py` 7 passed, `tests/test_byte_model.py` 6 passed, `tests/test_model.py` +
`tests/test_bpb.py` + `tests/test_config.py` 82 passed, `tests/test_trainer.py` 18 passed,
`tests/test_config_keys.py` + `tests/test_config_defaults.py` passed. `ruff check`, `ruff format --check`,
`mypy src` clean.

## Not done

- No S2 isoFLOPs screen, no curriculum A/B, no paired BPE baseline re-score, no 64-window confirm.
- No GPU first-byte-only negative-control arm (unit test exists).
- No document-boundary EOS stream: `train.bytes` is a flat byte stream; EOS is only the row-tail aux target.
- Context is capped at seq_len=2048 patches; 0.85 window margin plus threshold calibration gives ~1,740 patches
  at T=4.5 (not full 2,048).
- No checkpoint saved, no resume/eval CLI path for byte checkpoints, no speed claim, no multimodal modes.
- Changes uncommitted; report in `wt-byte/research/EXP-SURPRISEPATCH-S1.md`.

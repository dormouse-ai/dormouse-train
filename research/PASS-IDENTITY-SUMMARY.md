# Per-pass signals: can the loop know which pass it is on?

2026-12-09. Four arms, 3000 steps each, one stream, one seed, one step count.
The control reproduces the measured problem: by step 3000, eight passes beat two
by 0.0062 BPB, not 0.02, and the 16-pass point is worse than the 8-pass point.

## Protocol

Body: 3 blocks x d=768, KDA/KDA/GQA, d_ffn 3072, vocab 32768, seq_len 2048, ternary
weights with nvfp4 GEMMs, whole stack looped, residual form, write-gate curriculum
-2.2 to 2.2, per-pass loss weight 0.5, 7 supervised extra passes. Data: hard15
`train.bin` (4.0 GB) and its `heldout.bin`, seed 7. 3000 steps x 2048 tokens = 6.14M
tokens, AdamW lr 1e-4 WSD, grad checkpointing, EMA 0.995 from 50%.

| arm | signal | parameters | added |
|---|---|---:|---:|
| P0 | off | 17,783,999 | 0 |
| P1 | pass-index embedding, added before the blocks | 17,790,143 | 6,144 |
| P2 | FiLM `(1+gamma_k)*B(h)+beta_k` on the pass output | 17,796,287 | 12,288 |
| P3 | rank-4 adapter `x+(x@down_k)@up_k` on the pass output | 17,833,151 | 49,152 |

## Step-0 parity

Same seed, same short held-out window, CPU, one forward per arm. The signal parameters
are zero (`embed`, `film`) or leave a zero `up` factor (`adapter`).

| arm | max abs logit difference | bit-identical |
|---|---:|---|
| P1 | 0.0 | yes |
| P2 | 0.0 | yes |
| P3 | 0.0 | yes |

Artifact: `parity.json`. The adapter's `down` draw uses a private generator, so it does
not consume the global seed; every arm builds the same block weights.

## Final pass curves, step 3000, 32 held-out windows

| arm | BPB@1 | BPB@2 | BPB@4 | BPB@8 | BPB@16 | 8 vs 2 (paired) |
|---|---:|---:|---:|---:|---:|---:|
| P0 | 2.0257 | 2.0121 | 2.0085 | **2.0059** | 2.0085 | 0.0062 +/- 0.0009 |
| P1 | 2.0137 | 2.0018 | 1.9990 | **1.9966** | 1.9994 | 0.0052 +/- 0.0007 |
| P2 | 2.0205 | 2.0120 | 2.0086 | **2.0058** | 2.0086 | 0.0062 +/- 0.0009 |
| P3 | 2.0593 | 2.0491 | 2.0450 | **2.0414** | 2.0440 | 0.0077 +/- 0.0011 |

The paired column is the mean 2-pass minus 8-pass BPB on the same 32 windows, with
its standard error. All arms improve on 8 vs 2, and all turn up at 16. None is close
to the 0.02 gate. At step 500 the control's 2-vs-8 gap was 0.0203 BPB; by step 1500 it
was 0.0036. Training collapses the value of the extra passes.

## Relative state change per pass, step 3000

| arm | pass 2 | pass 3 | pass 4 |
|---|---:|---:|---:|
| P0 | 0.1693 | 0.0426 | 0.0343 |
| P1 | 0.1293 | 0.0338 | 0.0331 |
| P2 | 0.1408 | 0.0359 | 0.0347 |
| P3 | 0.1368 | 0.0358 | 0.0347 |

Cosine between consecutive states: 0.9997 to 0.9999 in every arm. The residual form
already moves the state by 3.4e-2 on pass 3, so gate 1 is satisfied by the control
itself; it detects the pure form's 5e-6 fixed point, not an inert signal.

## Checkpoint table (8 windows at 500/1500, 32 at 3000)

| arm | step | BPB@2 | BPB@4 | BPB@8 | 2-8 | move3 |
|---|---:|---:|---:|---:|---:|---:|
| P0 | 500 | 2.4512 | 2.4416 | 2.4310 | 0.0203 | 0.0439 |
| P0 | 1500 | 2.1606 | 2.1581 | 2.1570 | 0.0036 | 0.0397 |
| P1 | 500 | 2.4568 | 2.4500 | 2.4427 | 0.0141 | 0.0423 |
| P1 | 1500 | 2.1831 | 2.1813 | 2.1814 | 0.0017 | 0.0397 |
| P2 | 500 | 2.4610 | 2.4554 | 2.4505 | 0.0105 | 0.0444 |
| P2 | 1500 | 2.1863 | 2.1841 | 2.1836 | 0.0027 | 0.0414 |
| P3 | 500 | 2.4535 | 2.4499 | 2.4480 | 0.0056 | 0.0460 |
| P3 | 1500 | 2.1994 | 2.1958 | 2.1938 | 0.0056 | 0.0434 |

## Gates

1. pass-3 state change > 1e-3: PASS for every arm, including the control (0.034-0.043).
2. curve still falls at 8, not flat at 2: PASS in the narrow sense (8 < 4 < 2), but the
   4-to-8 gain is 0.002-0.003 BPB and 16 is worse than 8.
3. 8 passes beat 2 by > 0.02 BPB: FAIL for all four arms (0.005-0.008).

## Did the model use the signal?

Zeroing the learned signal at evaluation, same window, average weights:

| arm | ablation, BPB worse | learned per-pass numbers |
|---|---:|---|
| P1 | **+0.00857** (live +0.00715) | `e_k` norms 0.032-0.072, pairwise cosine -0.33 to 0.998 |
| P2 | +0.00015 (live +0.00020) | gamma mean -0.00186 to -0.00164, spread 8.2e-5; gamma pair distance 0.044 |
| P3 | +0.00002 (live -0.00003) | `up` norms 0.078-0.160, `down` norms 1.10-1.14 |

P1 is load-bearing but spends the signal on a base-model gain: it is better than P0 at
every pass count (1-pass 2.0137 vs 2.0257; 8-pass 1.9966 vs 2.0059), and its 2-vs-8 gap
is slightly smaller than the control's. P2 and P3 learn non-zero, distinct per-pass
parameters and are then ignored in the function: a post-map scale/shift or rank-4 map is
absorbed by the residual blend and the final RMSNorm. P3 is also the worst arm in
absolute BPB (2.0414 at 8), 0.035 worse than P0.

## Cost

Steady-state tokens/s: P0 3228, P1 3388, P2 2925, P3 2800. The card was shared with a
separate 138M run for part of the session, so these are not a clean cost measurement;
the parameter counts (0/6k/12k/49k) are. The card had 5.1-9.4 GiB free before launches;
disk had 55 GB free.

## A shared-path bug found and fixed

`PerParamClip` seeded each parameter's reference from its first gradient. The adapter's
`down` factor has an exactly zero first gradient (`up` is zero), so the reference was 0,
the ceiling 0, and `down` stayed at its initial draw for the whole run. Confirmed in
`runs/passsig/p3_clipbug`: `down` norms equal the initial draw to 0.0 after 500 steps.
Fixed in `gradclip.py` by re-seeding a zero reference from the first non-zero peak, with
a regression in `tests/test_gradclip.py`. P3 was retrained from scratch with the fix;
the first P3 run's numbers (1500-step partial) are kept for the record. P0/P1/P2 were
unaffected: their clip references were non-zero at step 0 (checked in the checkpoints).

The fused Triton path (`paramtail.py`, `paramtail_triton.py`) was being rewritten by
another process while this file was written; its kernel carries the same re-seed rule,
but the current caller is one argument short, so
`tests/test_checkpoint.py::test_the_gradient_clip_state_is_in_the_checkpoint` and
`tests/test_trainer.py::test_a_resume_refuses_a_rebuilt_corpus` fail with a Triton
`TypeError`. That is the concurrent edit, not the measured mechanism: the P3 run's
`down` moved, so the path it used applied the fix.

## Artifacts

- `runs/passsig/{p0,p1,p2,p3}/run.jsonl`, `ckpt_step{500,1000,1500,2000,2500,3000}.pt`
- `runs/passsig/{arm}_move_{500,1500,3000}.json`: movement, per-pass CE, signal, ablation
- `runs/passsig/{arm}_curve_{500,1500,3000}.json`: pass curves
- `runs/passsig/{arm}_delta_3000.json`: paired 2-vs-8 delta with SEM
- `runs/passsig/parity.json`: step-0 parity
- `runs/passsig/p3_clipbug/`: the pre-fix adapter run

Commands: `python -m dormouse_train.cli train --config configs/passsig_pN.toml` with
`DORMOUSE_CKPT_COPY=1`, then `tools/pass_state.py`, `tools/pass_curve.py`,
`tools/pass_delta.py`, `tools/pass_parity.py`, `tools/passsig_report.py`.

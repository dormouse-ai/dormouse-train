# EXP-CGW-RESULT — CGW GPU arm (650M, 4000 steps): KILL

Date: 2026-12-22. Implementer subagent. GPU: RTX 5070 Ti 16 GiB.
No checkpoints saved, no git commits. GPU wall **2.49 h** total
(two smokes 81 s + two 4000-step runs, 4435 s train each; 4445 s incl. eval
per run). CPU PPM-4 precompute 101.5 s (0 GPU-h).

## Verdict

**KILL** for both CGW weight variants at the pre-registered gate
(kill if Delta BPB > -0.02; PASS <= -0.05). Both variants are worse on
agentic-special and neither variant reaches -0.02 on eval-contract
(variance -0.0031, excess +0.0797). Mean-weight control PASS. Shuffled-w
GPU control not run; see section 4.

## 1. Exact PPM-4 H for the training stream (CPU, 101.5 s)

- Exact 4000 training windows: seed 7, batch 1, `pack_docs=4`, 8192 tokens/step
  = 32,768,000 positions; starts match `/tmp/opencode/ecrd_starts.bin` exactly.
- SA-IS over all 319,775,678 `train.bin` tokens; contexts are per 2048-token
  document, length 1..min(4,p+1), interpolated Witten-Bell PPM identical to
  step 0 (`P_l(y|c) = (N_c(y) + V_c P_{l-1}(y)) / (n_c + V_c)`, base unigram
  add-0.5, vocab 32773). No top-M truncation.
- Unique contexts: k=1 32,628; k=2 3,729,101; k=3 12,417,943;
  k=4 18,904,873. CSR follower pairs: k1 14,568,927; k2 57,577,410;
  k3 60,847,469 (k4 not stored).
- Training-stream H: mean **1.808232** nats, p50 1.725881, p99 5.018184,
  max 8.019712 (train-domain contexts are much more covered than
  eval-contract mean H 3.338775).
- Validation: H on all 64 eval-contract windows vs step-0
  `/tmp/opencode/cgw_ppm_tokens.bin`: max abs diff **2.38e-7**, mean diff
  **7.27e-8** (float32 output rounding; double path matched). Formula is the
  same for train and eval.

## 2. Implementation (patched `wt-phase0-snap` source, CUDA graph)

- `model/loss.py` chunked loss adds:
  - `fixed_mass`: weighted CE sum fixed denominator, no host reads;
  - `cgw_h` (excess): per 2048-row chunk `ce = F.cross_entropy(logits, y, reduction='none')`,
    `r = relu(ce.detach() - H_rows)`, accumulates `sum(r*ce)` and `sum(r)`.
    Loss = `sum(r*ce) / max(sum(r), 1e-12)`; gradient is `sum(r_t grad CE_t)/sum r_t`;
    per-batch weights `w_t = r_t / mean(r)` have mean 1 by construction.
    Preserves the baseline checkpointed chunked loss and bf16 head arithmetic.
- Variant (b) variance: fixed `w_t = (1/(eps + H_t)) / mean(1/(eps + H_t))`
  per step, **eps = 1.0** (unspecified in idea; documented here). Weight range
  0.1471..2.9507, per-step mean abs err 4.4e-16, zero-weight frac 0.
  Effective sample size `(sum w)^2 / (N sum w^2)` = **0.807** (about 19% fewer
  effective tokens per step at fixed 8192 tokens).
- Variant (a) excess: online per-step detached excess. The idea specifies
  recompute every ~500 steps; this implementation recomputes from each step's
  current forward CE (zero-staleness limit) to avoid extra GPU forwards.
  Deviation noted: no stale 500-step snapshot and no fixed beta floor
  (`w ∝ r_t` as in task wording).
- Both runs: 4000 steps, seed 7, lr 2e-5, exact `attnres_2e5n` config data and
  schedule (only `out`, `eval_every=1000000` changed). Journals:
  `cgw_steps=4000`, `graph_replay=4000`, `nan_check=4000`, peak 8.596 GiB;
  median step_s 1.1041 (variance) / 1.1042 (excess). No checkpoints written.

## 3. Results (baseline = attnres_2e5n final ckpt, bf16 re-eval)

### agentic-special, 16 windows x 2048 = 32,768 scored tokens

| arm | BPB | nats/tok | Delta BPB | paired SE | 95% CI | paired t | windows better |
|---|---:|---:|---:|---:|---|---:|---:|
| baseline | 3.210864 | 6.480469 | 0 | - | - | - | - |
| variance (b) | 3.296991 | 6.654297 | **+0.086126** | 0.013990 | [+0.0587, +0.1135] | +6.16 | 0/16 |
| excess (a) | 3.327957 | 6.716797 | **+0.117093** | 0.014343 | [+0.0890, +0.1452] | +8.16 | 1/16 |

### eval-contract, 64 windows x 2048 = 131,072 scored tokens

| arm | BPB | nats/tok | Delta BPB | paired SE | 95% CI | paired t | windows better |
|---|---:|---:|---:|---:|---|---:|---:|
| baseline | 1.929771 | 6.139160 | 0 | - | - | - | - |
| variance (b) | 1.926701 | 6.129395 | **-0.003070** | 0.003054 | [-0.0091, +0.0029] | -1.01 | 25/64 |
| excess (a) | 2.009430 | 6.392578 | **+0.079659** | 0.003171 | [+0.0734, +0.0859] | +25.12 | 1/64 |

Gate: KILL if Delta BPB > -0.02 (either stream); PASS screen <= -0.05.
- variance: agentic +0.086 -> KILL; contract -0.0031 -> KILL (not significant,
  magnitude far below 0.05).
- excess: both streams positive -> KILL.
- **CGW verdict: KILL.** No PASS screen, no 2-seed confirm.

## 4. Controls and integrity

- `mean_weight=1`: **PASS** for variance (per-step normalized, max row-mean
  error 4.4e-16, global mean 1.0) and by construction for excess
  (`r / mean(r)`).
- Shuffled-w control: implemented (`CGW_SHUFFLE=1` permutes H/weights across
  positions within each step, fixed seed 12345, per-step mean stays 1, code
  ready and unit-checked) but **not run on GPU**. Reason: a third 4000-step
  run is +74 min (+1.24 GPU-h -> 3.73 GPU-h), over the 2.5 GPU-h cap. Since
  both main arms already fail the kill threshold on main training runs, the
  shuffled control cannot change the verdict.
- Baseline per-window JSON taken from `wt-ecrd/runs/baseline_eval_windows.json`
  (same bf16 path, matched journal values 3.210864 / 1.929771).
- CPU math checks: weighted CE and excess gradients match independent
  reference to 0.0 / 4.8e-7; excess zero-denominator guard returns finite loss
  0 and zero gradient.

## 5. Interpretation / what was not done

- Variance weighting strongly downweights high-H tokens and loses about 19%
  effective tokens per step (E[w]^2/E[w^2]=0.807). It improves eval-contract
  by only 0.003 BPB (paired CI includes 0) and degrades agentic-special by
  0.086 BPB: the shift toward low-entropy train-domain contexts does not
  transfer to the held-out mix.
- Excess weighting removes `CE < H` easy tokens and upweights heterogeneous
  low-H contexts; it hurts both streams, more on agentic (+0.117).
- Caveats: variant (a) used online current-batch detached CE rather than a
  500-step stale snapshot (stronger bias/noise, no extra forward); a frozen
  baseline-CE `r_t` arm was not run (would need ~25 min extra forward GPU).
  No sweep of eps for (b), no beta floor for (a), single seed, agentic eval
  is 16 config windows (32,768 tokens), not the full 230k set.
- Code/artifacts: `wt-v3/research/cgw-2026-12-22/` (`cgw.patch`,
  `tools/cgw_train_ppm.cpp`, `tools/cgw_driver.py`, `tools/analyze.py`,
  configs, `variance_eval_windows.json`, `excess_eval_windows.json`,
  `*_analysis.json`, `journals/*_run.jsonl`, `cgw_H_stats.json`).
  H arrays (`H_train.bin` 131 MB, `H_eval.bin`) live in `/dev/shm/cgw_work/`
  and are regenerable in 102 s CPU; not copied to `/home` (3.5 GB disk cap).

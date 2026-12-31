# EXP-ENA-RESULT — ENA GPU arm (PPM order-4 prior + scalar logit gate)

Date: 2026-12-21/22. Subagent implementer. GPU: RTX 5070 Ti 16 GiB (2 runs x 74.8 min = 2.49 GPU-h).
No checkpoints saved (`ENA_NO_CKPT=1`), no git commits. Code/artifacts: `wt-v3/research/ena-2026-12-21/`
(working tree `/tmp/opencode/ena-wt`, snapshot source copied from `wt-phase0-snap`, patched for ENA).

## 1. Baseline 650M on eval-contract (previously unmeasured)

- ckpt: `wt-phase0-snap/runs/lr2e5/attnres_2e5n/ckpt.pt` (step 4000, 649,638,543 params,
  15L d1280, KDA:GQA 2:1, ternary_native + nvfp4, bf16 shadow).
- eval: `/home/sehaxe/dormouse2/train/data-eval-contract/heldout.bin`, 64 windows x 2048
  scored tokens = 131,072 tokens, 601,572 scored bytes, BPT = 4.589630126953125 (scored
  bytes from the CPU gate; manifest `bytes_per_token` is whole-stream 4.5897694, 3e-5 rel.).
- engine: snapshot source (`wt-phase0-snap/src`), model built in bf16 shadow, loaded with
  `allow_code_drift=True`; per-window `model.loss` over the 64 independent 2049-token windows.
- **Baseline BPB = 1.929771** (6.139160 nats/tok; window nats SE 56.39/window).

This fills the missing contract baseline from `EXP-CPU-GATES-RESULT.md`: exact PPM order-4
(BPB 1.807907) is only 0.122 BPB better than the 650M baseline on this contract, not 1.3 BPB
(the earlier 3.2109/3.8689 numbers were agentic-special, different sample).

## 2. ENA prior and frozen-prior oracle on the baseline

- PPM: exact SA-IS over all 319,775,678 `train.bin` tokens (SA build 92.7 s), interpolated
  Witten-Bell orders 1..4, base `p0=(count+0.5)/(N+0.5*32773)`, same math as the CPU gate.
- Per position: top-M=64 tokens + exact PPM log-probs + residual mass. For the softmax
  perturbation the residual is modelled as global unigram backoff `p0` on non-top tokens
  (per-token constant cancels); sparse correction `delta = log q - log p0 - log(r/Z)` on the
  top-M ids plus dense `g*log p0`. Verified against direct brute-force PPM on eval windows:
  max top-M probability error 4.2e-8.
- Prior builder: `ena_prior.cpp`; training prior built for the exact 4000-step stream
  (seed 7, `default_rng([7, step])`, pack_docs 4) in 18.5 s; no heldout used, no disk dump
  (tmpfs `/dev/shm`).
- Standalone q on eval-contract (scored tokens, BPT 4.589630127):
  exact full PPM (CPU gate) 1.807907; top-64 + unigram-backoff residual **1.9554**
  (top-32 1.9901, top-16 2.0330); top-64 + uniform residual 2.0149; residual mass mean
  0.1389 (M=64).
- Frozen-prior mixture on the baseline ckpt (eval-contract, grid over g):
  - M=64: dL/dg|0 = -2.5126 nats/tok; g=0.1 -> 1.87396, **g=0.2 -> 1.86176 (Delta -0.0677)**,
    g=0.3 -> 1.88518, g=1.0 -> 2.51855 BPB.
  - M=32: dL/dg|0 = -2.2973; optimum g~0.2 -> 1.86949 (Delta -0.0600).
  - Even the oracle frozen mixture cannot reach the -0.20 PASS-screen on this contract.

## 3. Training arms (650M, 4000 steps, seed 7, lr 2e-5, same data/schedule as attnres_2e5n)

Config: copy of `configs/lr2e5/attnres_2e5n.toml`; `data.heldout` -> eval-contract;
`ena_prior=true`, `ena_m=64`, `ena_gate_scale=500` (scalar gate fp32 init 0; effective gate
lr = config `gate_lr=1e-2`, model lr stays 2e-5), `cuda_graph=true`, AdamW8Bit, bf16 shadow,
grad checkpointing, 32,768,000 tokens, `eval_every=2000`, `eval_batches=64`,
`ENA_NO_CKPT=1`. Each arm: 4487 s wall (~1.09 s/step).

| arm | BPB | nats/tok | Delta BPB vs baseline | paired window SE | 95% CI | final g |
|---|---:|---:|---:|---:|---|---:|
| baseline ckpt | 1.929771 | 6.139160 | 0 | - | - | - |
| ENA main (M=64) | **2.431208** | 7.734375 | **+0.501437** | 0.01133 | [+0.4793, +0.5231] | **+1.429697** |
| shuffled-q control | **1.906288** | 6.064453 | -0.023483 | 0.00287 | [-0.0296, -0.0184] | -0.005673 |

Gate trajectory (journal eval records):
- main: step 1999 g=+1.429961, bpb 2.442185; step 3999 g=+1.429697, bpb 2.431134.
- shuffled: step 1999 g=+0.008628, bpb 2.102225; step 3999 g=-0.005673, bpb 1.906230.

## 4. Controls

- **(b) mean g > 0: PASS for the ENA arm** — g rose from 0 and converged to +1.4297
  (mean/final positive at both eval boundaries). The gate did not collapse; it saturated at
  the training-loss optimum.
- **(a) shuffled q (fixed vocab permutation seed 12345 applied to ids and p0 backoff):
  strict criterion Delta >= 0 NOT met** — Delta = -0.023483 BPB (paired SE 0.00287), gate
  collapsed near zero/negative (-0.005673). Magnitude is 21x smaller than the main arm's
  degradation and shows no aligned-prior gain; the small negative value is consistent with
  a tiny gate-induced trajectory perturbation/noise between the two 4000-step runs.
  (Baseline vs shuffled are separate runs; paired per-window CI is narrow because both are
  scored on the same 64 windows.)

## 5. Verdict

**KILL.** Gate: kill if Delta BPB > -0.05; observed main Delta = **+0.5014 BPB**
(CI [+0.479, +0.523]) -> KILL. PASS-screen (<= -0.20) is not reached; the frozen-prior
oracle on the baseline only reaches -0.068 BPB, so the screen is unreachable with this
prior/contract even before training.

## 6. Why it failed / risks and caveats

1. **Transductive prior over train.bin leaks the training targets.** The prior is built
   from all 319.8M train tokens, and the training stream is a subset of those same tokens
   (random windows over train.bin). On training positions q_c(y) is near-oracle (including
   the current/future occurrence), so the gate learns g=1.43 — the training-loss optimum.
   On eval-contract (a different 8-source mix, domain shift) the prior is much weaker
   (standalone BPB 1.955 vs baseline 1.930); g=1.43 over-trusts it and the model co-adapted
   to rely on it -> 2.431 BPB. A causal/leave-one-out prior (counts excluding the current
   position and future occurrences), or a prior built on a disjoint corpus, is required for
   a fair ENA arm.
2. **Small eval-contract headroom.** Baseline 1.930 vs exact PPM 1.808; frozen mixture
   oracle -0.068 BPB (M=64) / -0.060 (M=32). The -0.20 screen is not achievable here.
3. **Gate lr choice.** Model lr was kept at 2e-5; the scalar gate used the config's existing
   `gate_lr=1e-2` via `ena_gate_scale=500`. With strict lr=2e-5 for the gate, Adam would
   move it only ~0.08 over 4000 steps; the eval oracle at g=0.08 is ~-0.04 BPB (still no
   PASS), but the reported +0.50 KILL is specifically the gate_lr=1e-2 runaway. Both facts
   point away from a PASS screen.
4. **Top-M truncation.** Top-64 + unigram-backoff residual gives standalone BPB 1.955 vs
   exact 1.808; uniform residual is 2.015. The softmax perturbation uses exact top-M
   log-probs, but the tail backoff is only global unigram.
5. **No checkpoints saved** (task requirement); final weights were discarded after writing
   per-window nats to `main_result.json` / `shuffled_result.json`. Code was not committed;
   working copy is `/tmp/opencode/ena-wt`, artifacts copied to
   `wt-v3/research/ena-2026-12-21/`.

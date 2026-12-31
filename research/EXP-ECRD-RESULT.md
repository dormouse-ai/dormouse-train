# EXP-ECRD-RESULT — GPU arm for ECRD (Exact Conditional Risk Descent)

Date: 2026-12-21. Implementer subagent. No git commits, no checkpoint saved
(disk 3.5 GB free), GPU checked <2500 MiB before launch.

## Verdict

**KILL** at the pre-registered gate (`ΔBPB > −0.02` kills; improvement must be
≥0.02 BPB). ECRD is worse than the paired baseline on both eval streams:

| eval stream | scored tokens | baseline BPB | ECRD BPB | ΔBPB (ECRD−base) | paired SE | paired t | windows better |
|---|---:|---:|---:|---:|---:|---:|---:|
| agentic-special, 16 windows | 32,768 | 3.210864 | 3.242799 | **+0.031934** | 0.009319 | +3.43 | 1/16 |
| eval-contract, 64 windows | 131,072 | 1.929771 | 1.941129 | **+0.011358** | 0.002645 | +4.29 | 7/64 |

Loss (nats/token): agentic 6.480469 → 6.544922 (+0.064453); contract
6.139160 → 6.175293 (+0.036133). Both deltas are positive (worse) and
statistically significant in the paired per-window test; the gate is not met.
For reference, ×10 equivalent on this scale is about −0.42 BPB.

## Setup

- Model/data: exact `attnres_2e5n` config (649,638,543 params, 15L d1280,
  KDA:GQA 2:1, ternary+nvfp4, 650M), 4000 steps × 8192 tok = 32,768,000 tokens,
  seed 7, lr 2e-5, batch 1, pack_docs 4, `cuda_graph=true`, `adamw8bit`,
  bf16 shadow, grad checkpoint. The only config diff is `train.out`.
- ECRD targets: exact k-suffix empirical posterior over **full** `train.bin`
  (319,775,678 tokens; no heldout), built for the exact 4000 training windows
  (`TokenBin` seed 7, span 8192).
  - `k=8`, `n_min=2`, Dirichlet `alpha=0.1`, unigram add-0.5 backoff `u(y)`,
    top-M=16 followers stored explicitly, remainder + alpha on `u`:
    `q_c = sum_m N_c(y_m)/(n_c+alpha) δ_{y_m} + tail * u`.
    `n_c < 2` stays one-hot. Full train counts are transductive over the
    training corpus only; eval is the plain network with no `q_c`.
  - Why k=8: CPU gate full-train `m_8=71.82` (GO ≥3), `r_8=0.2597`; k=4
    (`m_4=970.7`) was not run as a second GPU arm.
  - Target stats over the 32.768M training positions: soft positions
    8,468,712 = **25.8445%** (matches `r_8=0.2597`); unique soft contexts
    3,854,967; mean entropy soft 0.751579 nats, all positions 0.194241 nats
    (>0); mean top-16 count coverage 0.992400; mean tail mass 0.029700; mean
    `n_c` soft 284.49; mean distinct followers 5.47.
- Loss: `CE(q_c, p_θ)` computed chunked as
  `logsumexp(z) − sum_m probs_m z[id_m] − tail * (u·z)`. One-hot rows are
  slot-0 prob 1, tail 0, so the same branch-free path scores both inside the
  CUDA graph. Verified against a direct soft-CE reference (loss diff 0.0,
  grad max diff 7.5e-9 on a small CPU test).
- Mechanism proof: journal counters `ecrd_steps=4000`,
  `ecrd_soft_tokens=8,468,712` (equals target stats), `graph_replay=4000`,
  `peak_gib=9.223` (baseline 8.596); median step 1.14 s vs baseline 1.1156 s.
- Baseline eval was re-run in bf16 on the saved `attnres_2e5n/ckpt.pt` with
  the same code: agentic 3.210864315, matching the baseline journal
  3.210864 exactly; contract64 baseline was measured here (1.929771). Paired
  per-window deltas use these two JSONs.

## Artifacts

- Code (wt-ecrd copy of wt-phase0-snap, no git): `tools/ecrd_targets.cpp`;
  edits in `src/dormouse_train/model/loss.py`, `model/model.py`,
  `model/model_loss.py`, `train/step.py`, `train/graph.py`,
  `train/trainer.py`; new `train/ecrd.py`, `eval/ecrd_windows.py`;
  `configs/lr2e5/ecrd_k8_2e5n.toml`.
- Run: `wt-ecrd/runs/ecrd_k8_2e5n/run.jsonl`, `eval_windows.json`,
  `ecrd_stats.json`; baseline `wt-ecrd/runs/baseline_eval_windows.json`.
- Build: `ecrd_targets 8 16 0.1 2 ecrd_starts.bin ecrd_targets_k8_M16.bin
  ecrd_stats_k8.json` (~16 s, 550 MB tmpfs file, deleted after run; regenerable).
- Train command: `ECRD_TARGETS=... ECRD_STATS=... ECRD_SKIP_CKPT=1
  ECRD_EVAL_JSON=... python -m dormouse_train.cli train --config
  configs/lr2e5/ecrd_k8_2e5n.toml`; wall 21:05:26–22:22:25 local (~77 min).

## Not done / risks

- No shuffled-q control (idea control (a)): requires a second 80-min GPU run.
  Control (b) target entropy >0 and soft fraction = r_k is verified above;
  control (c) index only train.bin, no heldout, is verified.
- No k=4 arm (`m_4=970.7`, 62.3% soft positions, mean soft entropy 1.65 nats,
  top-16 coverage 0.949) and no k=16 arm. k=4 is the main open question if
  this mechanism is revisited.
- No alpha grid (0.1 only), no n_min grid (2 only), no larger M, no shorter
  suffix backoff (used unigram only). With alpha>0 every soft target has a
  small unigram tail; `full_top_positions_soft` is 0 by construction.
- No checkpoint saved (ECRD_SKIP_CKPT=1); final ECRD weights are gone, only
  journal/eval JSON remain. Baseline checkpoint was evaluated, not modified.
- Agentic eval is only the config's 16 windows (32,768 tokens), not the full
  230k agentic sample; contract64 is 131,072 scored tokens. Single seed (7),
  no 2-seed confirm (not reached: screen failed).
- Interpretation: replacing one-hot CE by the k=8 empirical posterior hurts
  both in-domain-pretrain contract and agentic heldout at this underfit point.
  The soft target removes label-sampling noise but also adds bias toward the
  shorter-suffix marginal (mean 0.19 nats/token entropy on all positions);
  the 4000-step paired screen shows the bias dominates.

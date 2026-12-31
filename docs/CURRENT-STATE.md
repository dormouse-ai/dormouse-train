# Current state (2026-12-31)

One-page status of the v3 research line: architecture, measured mechanisms, and what
is safe to rely on. All numbers are from repository runs; source file given per row.
Status meanings: PASS = measured gate passed; NO-GO / FAIL = measured gate failed;
OPEN = implemented/measured but strict gate or parity not closed.

## Architecture in one block

- 650M-class recipe: 15 layers, `d_model=1280`, 20 heads, `["kda","kda","msa2"]` x5 =
  10 KDA + 5 MSA2-lite (GQA cut from this recipe; `650m_moe_latent_gqa.toml` keeps the
  GQA control). AttnRes P1, `loop_passes=1`.
- Routed path: K3 Stable LatentMoE E64, latent 192, top-1, shared expert full width
  128 (`d_ffn=128`), expert width 1024; SG-Top1 router with sign/QB controller;
  `moe_dispatch="stacked"` compact dropless dispatch.
- Storage/compute: ternary 2-bit weights (`ternary_native`), block 0 nvfp4; nvfp4
  per-16 E4M3 activations; AdamW8Bit + bf16 shadow; CUDA graph; fp4 activation
  checkpointing (`activation_store="fp4"` wired for AttnRes checkpoints).
- Parameters: 651.9M total / ~94.5M active (GQA); 653.6M total (MSA2).
- 2B E216 recipe: 1,999,638,321 total, 97,455,921 active, 516.3 MB packed file.
- Decode: 2.152 ms/token (~465 tok/s) batch-1 graph; IsoQuant 3-bit KV is 4.92x
  smaller than bf16 KV. Train: 192.95 ms/step / 42.5k tok/s / 6.634 GiB peak (GQA
  graph profile); 184.8 ms/step for MSA2 kl0 200-step run.
- Sources: `configs/650m_moe_latent_{gqa,msa2}.toml`, `docs/ARCHITECTURE.md`,
  `research/KERNEL-PRIORITY.md`, `research/EXP-MSA2-RESULT.md`.

## Mechanism status

| mechanism | status | measured result | source |
|---|---|---|---|
| MSA2-lite | PASS quality at noise; FAIL speed gate | 191M 4000-step 2 seeds: mean paired Delta BPB +0.0029 at 2048, -0.0028 at 8192 (sign flips by seed; gate +0.01 failed on seed0); attention speed 0.65x at 8192 k16, 1.62x at 32768 k16. 650M 200-step vs GQA: 2.661224 vs 2.655631 (+0.0056), 184.8 vs 205.5 ms. Shipped in 650M MSA2 configs. | `research/EXP-MSA2-RESULT.md`, `research/EXP-KDA-MIX-RESULT.md` |
| KDA-mix (replace KDA by MSA2) | NO-GO | No MSA2 arm faster than control (gqa_msa2 1.43x/1.19x, kda_msa2 1.66x/1.47x, all_msa2 2.17x/1.59x); mix_half 8192 fails +0.01 gate on both seeds; FLOPs only win replacing GQA on long context. | `research/EXP-KDA-MIX-RESULT.md` |
| AttnRes P1 | PASS (in production) | 191M 4000 steps: control AttnRes P1 2.0042 BPB vs dense 12L ~2.07 (-0.07); 4,756,224 AttnResLoop params, 19,200 active at P=1. Production 650M configs set `attnres=true`. | `research/EXP-ATTNRES-ALT-RESULT.md` |
| AttnRes alternatives (MSAR, mHC) | NO-GO | MSAR mean Delta -0.0053 BPB (gate -0.02), 10.2x slower, +811k params; mHC +0.0517 BPB, 4.4x slower. | `research/EXP-ATTNRES-ALT-RESULT.md` |
| PLE (per-layer n-gram embeddings) | PASS screen, not in shipped pretrain | Byte LM 8L: dense 1.7145 BPB vs PLE 1.6494, mean Delta -0.0651 (gate -0.03), seed0 -0.0670, seed1 -0.0632; table 268.4M params, +6.25% FLOPs with gate, no-gate equal MACs seed0 Delta -0.0658. One size/dataset, no checkpoints. | `research/EXP-NGRAM-PLE-RESULT.md` |
| IsoQuant 3-bit KV | PASS codec/storage | 52 B vs 256 B per (token, kv-head) for K+V = 4.92x; modes iso3/iso3k, prefix-cache snapshots, fused Triton codec tests; logit max diff on fixture 1.9e-3 (iso3) / 5.9e-5 (iso3k). | `tests/test_kvquant.py`, `tests/test_decode.py`, `src/dormouse_train/model/kvquant.py` |
| State-passing 128k | PASS mechanism; FAIL quality parity | CPU parity dense 4096 full vs 2x2048 carry hidden_max=0.0; 128k forward finite 3.95 s / 2.43 GiB. 200-step 128k: 15.75 s/step, 8320 tok/s, peak 8.521 GiB, BPB 2.7393 vs 32k GQA 2.7035 (+0.0357 worse). | `research/longctx/RESULT.md` |
| Muon (fused fp32 Triton) | FAIL | 3-seed mean 2.8604 BPB vs aligned AdamW8Bit fp32-shadow 2.6920 (Delta +0.1684) and bf16 graph 2.6837 (+0.1767); fused optimizer 1.3-1.6x faster but full step 0.75-0.78 s vs 0.194 s, peak 13.05 vs 7.34 GiB. | `research/MUON-RESULT.md` |
| 4-bit optimizer | FAIL / NO-GO | Offline only: naive 4-bit per-64 m/v damage +0.236 BPB; Had64 rotation cuts relative error 10.8% -> 9.16% (-15%), not enough to justify a gate. | `research/rotquant/RESULT.md` (section 5) |
| Loops / halting (191M) | NO-GO | Shared T=4 mean BPB 3.5486 vs dense 2.0704 (+1.48); halting mean 2.1847 (+0.114); T=4/8 seed1 collapses to ~4.96/5.00; T curve does not improve with depth. | `research/EXP-LOOPS-SCREEN-RESULT.md` |
| UpLoop upcycling (650M) | NO-GO | 1000 steps from step 8199: R=2 +0.0316 BPB, R=3 +0.0833 vs R=1 at 1.52x/1.72x ms/step; gates stayed near init 0.3. | `research/EXP-UPLOOP-RESULT.md` |
| RotQuant (Had64 weight/act rotation) | NO-GO | 191M 4000 steps 2 seeds mean Delta +0.0202 (seed -0.0258/+0.0661; gate <= -0.02); 650M 1000 steps +0.0370; fused overhead +3.6% (+7.3 ms/step). Offline weight MSE was positive, end-to-end gate failed. | `research/rotquant/RESULT.md` |
| TetraBack (nvfp4 scale gradient) | FAIL | 650M 200 steps seed 7: BPB 2.674116 vs 2.662238 baseline (+0.011878; gate <= -0.005); pre-FFN activation absmax grew +74.3% vs +47.6%. | `research/EXP-TETRABACK-RESULT.md` |
| SG-Top1 / LatentMoE | OPEN (selected for 650M; strict liveness fails) | 191M e64_l192 short PASS both seeds (Delta -0.073/-0.201); full q64 1x -0.0134 (misses -0.02 gate), 2x +0.0312, equal tokens vs dense191 +0.0785; full liveness ratio 4.19, dropped 0.903%, dead_zero 1/128. Non-latent SG-Top1 F46 Q1 +0.2967. | `research/EXP-LATENTMOE-RESULT.md`, `research/EXP-SGTOP1-RESULT.md` |
| FFN activations (situ/parglu/softcap) | KILL | mean Delta -0.0048 / +0.0287 / +0.0012 vs swiglu (gate >= 0.02). | `research/EXP-ACT-SCREEN-RESULT.md` |
| KDA grouped decay (SDA group-16) | FAIL | Partly faster (1.38x graph), but mean paired Delta BPB +0.0221 (gate +0.01), sign flips between seeds. | `research/EXP-ATTENTION-SDA.md` |
| Compact dropless MoE dispatch | PASS | `moe_dispatch="stacked"` with `_MOE_COMPACT=1` compacts to `tokens*top_k` rows, no capacity slots; test checks loss <1e-4 and grads <1e-5 vs eager past a tiny capacity. | `tests/test_moe_dispatch.py`, `src/dormouse_train/model/moe.py` |
| fp4 activation checkpointing | PASS (wired; config opt-in) | `_FP4Checkpoint` stores codes+scales (288 B vs 1024 B per 512 elems); 650M 200-step gate bf16 2.823570 BPB / 7.311 GiB vs fp4 2.808608 / 6.979 GiB, counter 20/20. | `research/ACTSTORE-2B-2026-12-26.md`, `src/dormouse_train/model/actstore.py` |
| 2B E216 | OPEN (short run) | Total 1,999,638,321, active 97,455,921, 516.3 MB packed; 16 GiB: 20 steps with step-cache off, pack_docs=2, fp4 store: 13.12 GiB peak, 291.6 ms/step, 14,049 tok/s, BPB 4.194. Config outside repo (`train/configs/pretrain_v6_2b.toml`). | `research/ACTSTORE-2B-2026-12-26.md` |

## Open risks

- MSA2-lite speed gate was measured without fused main-attention kernels; the 650M
  MSA2 config is shipped but 191M KDA-mix says KDA stays for now.
- SG-Top1 liveness (load ratio >3, dropped >0.1%) is unresolved; the controller is
  fp32 and QB is the default, but full-horizon audits still fail strict gates.
- 128k state-passing quality is not at parity; graph is disabled for `sleep_chunks>1`.
- 2B E216 has only a 20-step run and needs external config plus step-cache-off.
- Capability is unmeasured: all screens are held-out BPB; no downstream claim.

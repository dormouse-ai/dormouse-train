# RESEARCH50 — Staged MoE training within 16GB vs monolithic blocked accounting

2026-12-13. Spec sheet only; no training run. Sources: `SPARSE-35B.md` (staged
protocol §5, risks §8), `MOE3B.md` (23.05 GiB blocker §4, isoFLOP gate §6),
`CHEAP3B.md:243-265`. Tags: MEASURED (repo anchor), ESTIMATE (arithmetic),
DECISION, EXTERNAL (literature).

## 0. Verdict

| path | 16GB verdict | anchor |
|---|---|---|
| Monolithic 35B joint | NO, 259.1 GiB static, 17.4× over | MEASURED `SPARSE-35B.md:13,147` |
| Monolithic 3B joint (`moe3b_primary`) | NO, 23.05 GiB states vs 14.9 usable (+8.15 GiB); EMA-off 17.69 GiB still over | MEASURED `MOE3B.md:82-92` |
| Staged 35B (A→B→C→D) | YES per-stage, worst 10.70 GiB; ~301 d for 20B unique | MEASURED `SPARSE-35B.md:15-16,196-238` |
| Staged 3B-total (downsized here, §2) | YES per-stage, ≤~8.5 GiB, bf16-resident, no paging needed | ESTIMATE §2 |
| Staged *quality* vs dense/monolithic MoE | UNKNOWN — pilot in §4 decides; do not adopt before gate | `MOE3B.md:213-227` |

Staging buys VRAM feasibility, zero FLOP savings (`CHEAP3B.md:261-262`):
every pass still pays full forward+backward at N_active (`SPARSE-35B.md:163-165`).

## 1. Why staged (the accounting it escapes)

Monolith pays optimizer states on *all* params (8 B/p as-configured, 6 B/p
no-EMA: `MOE3B.md:82-85`). Staged phases pay states only on the trainable
slice and keep the rest as frozen bf16 (2 B/p) or paged ternary:
- 35B Stage B: frozen core 2.27 GB + 1 expert column (934.3M) ×6 B = 5.61 GB
  + partner slot 1.87 GB + 1.62 GiB overhead = **10.70 GiB** (`SPARSE-35B.md:196-202`).
- 35B Stage C: core 1.136B ×8 B = 9.09 GB + ternary experts 0.51 GB + overhead
  = **10.55 GiB** (`SPARSE-35B.md:216-218`).
- In-repo lever exists: `train/freeze.py:48` freezes named params
  (`MOE3B.md:89`); no optimizer offload exists (`MOE3B.md:86`).

## 2. Staged 3B-total downscale (ESTIMATE from MOE3B meta-builds)

Primary shape (`MOE3B.md:52`): L15 d768 F512 E160 k4 shared1, total
2,876,467,413, active 111.8M body+router (116.1M +embed). Split MEASURED at
`MOE3B.md:58-59`: attn 21.45M · shared 17.69M · routed 2,831.16M · router
1.84M · embed 4.29M. Core ≈ 45.3M; one expert column (same expert id ×15
layers) = 15·3·768·512 = 17.69M.

| stage | trainable | resident frozen | ESTIMATE peak | fit 14.9 GiB |
|---|---|---|---|---|
| A dense skeleton (widened, active-size) | 116.1M ×8 B | — | 0.87+1.62 ≈ 2.5 GiB | yes, trivially |
| B shard: 16 expert columns, core frozen, no EMA | 283.1M states (w2+g2+Adam2) 1.70 GiB | all-experts bf16 5.75 GB (incl. shard weights; add grad+Adam 4 B/p = 1.13 GiB) | 5.75+1.13+1.62 ≈ 8.5 GiB | yes (40-col shard ≈10.2 GiB also fits) |
| C router+core, experts frozen | 45.3M ×8 B = 0.34 GiB | experts bf16 5.66 GB | ≈8.4 GiB | yes, no ternary/paging needed at 3B |
| D SFT = C envelope | core+router | experts bf16 | ≈8.4 GiB | yes |

Contrast 35B: there Stage B/C fit only with ternary paging (9.42 GB export,
cold decode ≤10–40 tok/s, `SPARSE-35B.md:133`). At 3B the whole model is
bf16-resident (5.75 GB) — staging at 3B needs freeze machinery only, no
pager, no quantisation tax in B/C. Rate: ~41,800 tok/s local at active
116.1M = 3.6B tok/day (`MOE3B.md:101`); a 20B-pass reference (A5+B12+C2+D1)
≈ 5.5 d — wall-clock is *not* the binding constraint at 3B, unlike 35B
(301 d, `SPARSE-35B.md:237`). ESTIMATE ±30% for frozen stages
(`SPARSE-35B.md:164-165`); eager-dispatch overhead unmeasured (`MOE3B.md:104-105`).

## 3. External lessons (what transfers, what does not)

1. **Sparse upcycling** (Komatsuzaki/He et al., arXiv:2212.05055): identical
   dense-MLP copies + random router, then *joint* CPT; experts diverge via
   routing→gradient diversity. Small noise ≈ no effect, large noise hurts.
   Transfer limit: our Stage B has core+router frozen, so the joint-CPT
   symmetry-breaking loop is absent — cluster-assigned data must do the
   breaking instead (`SPARSE-35B.md:311-323`, risk 1). Noise is not a plan.
2. **Cluster-aware upcycling** (CVPR 2026): partition dense activations,
   per-expert SVD subspace init, router init = cluster centroids; beats
   noise/naive on symmetry breaking. Cheap analogue here: Stage-C router
   distillation to Stage-B cluster labels (centroid init by distillation).
3. **MoE-DisCo** (arXiv:2601.06855): decompose shared+1-expert submodels,
   K-means data subsets, train independently on cheap devices, average
   shared params (WP-SGD), reintegrate + short global fine-tune; matches/
   beats full training at 47–70% lower cost on Qwen1.5-MoE-2.7B /
   Llama-MoE-3.5B. This is the direct precedent for B→C. Difference (DECISION):
   we freeze the core in B instead of training+averaging per-submodel cores —
   cheaper, no averaging drift, but shared path never specialises per cluster.
   Optional arm B′ (DisCo-style core training+average) only if main arm passes.
4. **DeepSeek-V3** (arXiv:2412.19437): shared expert always-on + fine-grained
   routed (builder already matches: shared add `moe.py:162-166`, k≥2 forced
   by `MOE3B.md:114-122` probe — k=1 router grad ≈0 even at E=8); aux-loss-free
   bias γ=0.001 (builder `update_balance` already 0.001, `MOE3B.md:143-150`);
   tiny sequence aux α=1e-4; no token dropping; bias for selection only,
   weights from raw scores — builder deviation noted `MOE3B.md:147-149`
   (~5-line fix, §4 precondition P3). V3 trains joint from scratch; its
   results do not validate staging.
5. **Expert Couriers / migration** (Janus SIGCOMM'23, DEMI IWQoS'25,
   PlaceMoE): when expert bytes < token-batch bytes, move experts to tokens
   (data-centric), prefetch, co-locate co-selected experts. No canonical
   "Galaxy/Expert Couriers" paper found under those names (searched
   2026-12-13); operative equivalents are Janus/DEMI/DisCo. Single-GPU
   analogue: shard stays resident, cluster tokens stream to it — zero
   all-to-all in B; shard swap cost (283 MB bf16 per 16-col shard at 3B, from
   NVMe/host) is negligible vs days of shard training. Courier problem only
   bites at 35B inference paging, out of pilot scope.

## 4. Decisive pilot spec (isoFLOP, pre-registered gates)

Reuses `MOE3B.md §6` protocol exactly (lr 6.25e-5 WSD, warmup 1%, seed 7,
8192 tok/step, eval_batches 8, grad ckpt on; pilot shapes `MOE3B.md:54-55`:
MoE 586,326,125 total / 33.5M active k4 E128; dense 586,812,255 widened).
Pilot monolith fits VRAM (~6.0 GiB, `MOE3B.md:170-171`) — so the pilot can
measure staged-vs-monolithic quality directly, which 3B scale cannot.

**Arms (equal total FLOPs incl. Stage A):**
| arm | steps | tokens (passes) |
|---|---|---|
| Dense (reference) | 800 × 8192 | 6,553,600 |
| Monolithic MoE joint | 12,432 (800×15.539, `MOE3B.md:166`) | 101,842,944 |
| **Staged**: A dense skeleton 400 steps (50% FLOPs) → upcycle → B cluster-shard 4,973 MoE steps → C router+core 1,243 MoE steps | 400 + 6,216 active-path | A 3,276,800; B 40,738,816; C 10,182,704 |

Arithmetic: remaining 50% = 400 dense-equiv ×15.539 = 6,216 MoE steps, split
B:C = 80:20. Evals at FLOP-equivalents 200/400/600/800 as `MOE3B.md:167-168`.

**Stages.**
- A: train `pilot_dense` 400 steps. Upcycle: every routed expert = dense FFN
  slice/copy (function-preserving at init: identical experts + renormalised
  top-k weights reproduce the dense FFN regardless of router); shared expert
  = dense copy. No noise (lesson §3.1: noise ≈ no effect; symmetry broken by B).
- B: core+router frozen (`train/freeze.py`). Clusters fixed *before* router
  exists: K=16 groups by deterministic domain/length buckets or embedding
  K-means K=16 (DisCo §3.2 analogue), each shard trains 8 of 128 experts on
  its cluster only; cycle shards round-robin (not 16 sequential epochs of one
  cluster — bounds forgetting, §5). Router forced to shard assignment in B
  (hard routing), balance bias frozen.
- C: experts frozen; router+core at 0.1× Stage-A final LR
  (`SPARSE-35B.md:213`); targets = cluster labels (distillation) + LM loss;
  aux-free bias active (γ=0.001 builder default). This is the router-only
  joint tune: DECISION — core included because router-only on a frozen core
  cannot repair switch-cost BPB; router-only ablation is a follow-up arm.

**Preconditions:** P1 GPU0 free + gpulock (`MOE3B.md:173-175`); P2 30-step
timing probe for eager overhead; P3 (optional, not gate-blocking) V3
weightScores fix `MOE3B.md:210-211` — if applied, apply to all MoE arms.

**Gates (all must pass to adopt staged; any fail = stop):**
1. *Switch cost*: BPB(upcycled, pre-B) − BPB(Stage A) ≤ +0.03 on heldout.
   Bigger ⇒ stop, ship dense skeleton (`SPARSE-35B.md:185-188`).
2. *Primary BPB (pre-registered, `MOE3B.md:186-187`)*: staged BPB ≤ dense+0.01
   ⇒ adopt; worse by >0.03 ⇒ reject staged MoE at this scale. Report also vs
   monolithic MoE BPB (diagnostic: staging penalty = staged − monolithic).
3. *Router liveness* (per layer, checkpoint probe `MOE3B.md:182-183`):
   router grad norm >0 in 15/15 layers; randomising router weights worsens
   BPB by >0.01 (ROUTER-INERT pattern, `SPARSE-35B.md:319-321`); dead experts
   <20%; hit-entropy reported (`expert_hits`), no layer collapses to ≤k experts.
4. *Symmetry actually broken*: mean pairwise cosine of expert outputs on
   heldout <0.99 (identical copies = 1.0) and router→cluster-label accuracy
   on heldout > chance×2 (K=16 ⇒ >12.5%). Fail ⇒ B did not specialise; the
   whole staged premise is void regardless of BPB.
5. *VRAM*: measured peak ≤14.9 GiB every stage (pilot expectation ~6 GiB).

**Commands** (adapted from `MOE3B.md:178-183`, GPU0):
```
cd /home/sehaxe/dormouse2/train
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python -m dormouse_train.cli train --config runs/moe3b/pilot_dense.toml --steps 400   # Stage A (then continue same ckpt to 800 for dense arm)
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python -m dormouse_train.cli train --config runs/moe3b/pilot_moe.toml --steps 12432   # monolithic arm
# staged B/C: freeze-config variants of pilot_moe (core frozen in B; experts frozen in C) — config work, not yet written
# then read bpb/tok_s/peak_gib from runs/moe3b/pilot_{dense,moe}/run.jsonl (step=done-1)
```
Ideal wall both reference arms ≈13.2 min at 29.10 TFLOP/s (`MOE3B.md:169`) +
eager overhead (probe P2). Staged wall = same FLOPs by construction.

## 5. Risks carried into the pilot (ranked, `SPARSE-35B.md:311-348`)

1. Identical-expert collapse if B clusters are wrong/unbalanced — gates 3+4.
2. Sequential forgetting: round-robin shards + frozen core in B bound it;
   Stage C core drift can still invalidate early experts — measure BPB by
   shard age if gate 2 is marginal.
3. Per-expert ternary tax unmeasured at shard token counts
   (`SPARSE-35B.md:302-307`); pilot runs bf16, so a passing pilot does *not*
   clear ternary export — separate quantisation-delta gate before any
   ternary claim.
4. Router distilled to clusters ≠ router optimal for LM; cluster→expert
   1:1 may cap quality vs free routing (monolithic arm quantifies this).
5. Density metric: even a passing 3B staged model loses per-export-GB vs
   600M dense (`SPARSE-35B.md:286-296`); adoption criterion is BPB@isoFLOP,
   not bytes — DECISION for owner.

## 6. Bottom line

Staged training dissolves the 23.05 GiB monolith blocker at 3B (≤8.5 GiB/
stage, bf16-resident) and at 35B (10.7 GiB worst stage, paged). Whether it
beats dense at isoFLOP is exactly what the §4 pilot decides in ~30 min of
GPU time once GPU0 frees. Until gates 1–4 pass: **staged MoE = feasible
unproven; monolithic 3B local = impossible; dense remains the default.**

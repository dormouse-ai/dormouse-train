# 3B-total MoE (3–5% active) + isoFLOP pilot gate — design, elastic top-k, aux-free balancing

2026-12-12. New files only: this doc + `runs/moe3b/{moe3b_primary,moe3b_fallback,pilot_moe,pilot_dense}.toml`.
No `src/` edits, no commit. Tags: **MEASURED** (built/ran this session, file:line),
**ESTIMATE** (arithmetic from measured anchors), **DECISION**, **NOT MEASURED**.

## 0. Verdict up front

Shape designed and **meta-build verified** (primary + fallback + both pilot arms).
Monolithic 3B training on the 16GB card is a **BLOCKER** (23.05 GiB states vs 14.9 usable,
§4). IsoFLOP pilot **NOT MEASURED**: GPU0 held by `vision_smoke.py` pid 82304
(13,130 MiB; step 2,680/8,000 at 21:23, ~1.79 s/step ⇒ ~2.5h left) through every poll;
never killed, GPU1 never touched. Exact queued commands in §6. Gate (MoE BPB ≤ dense+0.01
at equal FLOPs ⇒ adopt; worse by >0.03 ⇒ reject) is **PENDING**, neither passed nor failed.

## 1. Prior MoE evidence (verified citations, one correction)

- 191M degenerate 1+1 (shared+1 routed, inert router): widened dense wins by **0.4975
  BPB@800** — `research/MOE-VS-DELTA.md:215,217` (A 3.6053 vs B 3.1078). **MEASURED.**
- 16-expert top-2: **−0.0011 BPB, ×1.5–2 step time** — `research/ROUTER-INERT.md` (§2:
  `SHIPPABLE-MECHANISMS.md:34` ×1.7; `SPEED-FIX-DENSE.md:7` gather/scatter ×1.5–2;
  `MEMORY-HALF-WORKS.md:10` BPB 1.7429 vs 1.7440). Correction to the brief: the ×1.5–2
  figure is not in MEMORY-HALF-WORKS (its tok/s table `:22-25` shows S 6,164 vs D 30,154,
  a different/older eager measurement). Either way: classified a loss at 191M. **MEASURED.**
- 33B-total/3B-active staged = 301d for 20B unique tokens on 5070Ti-class —
  `research/SPARSE-35B.md:237`. This task is the 3B-total downscale of that idea. **MEASURED doc.**
- Ladder anchors used below: 29.10 TFLOP/s median (`SCALING-LADDER.md:14`), 8 B/param
  as-configured / 6 without EMA (`:71-77`), export 2.1667 bits/param (`:16,97-99`). **MEASURED.**

## 2. Shape (builder-true; CSA/HCA absent ⇒ P2 debt, not faked)

Builder facts (**MEASURED**, `src/dormouse_train/model/moe.py`, `block.py`):
shared expert and every routed expert are full `SwiGLU(d, d_ffn)` at the *same* `d_ffn`
(`moe.py:67-75`); router `Linear(d, E, bias=False)` (`moe.py:76`); SwiGLU = 3·d·F params
(`block.py` SwiGLU gate/up/down, rank 0). Attention kinds are only `("gqa","kda","parallax")`
(`config.py:38`) — **no csa/hca kinds exist** (`NEXT-MODEL-ARCH-v3.md:251-256`), so the
period-4 [kda,kda,csa,hca] mix is designed with the production builder pattern
`["kda","kda","gqa"]` (2:1 KDA:GQA, `configs/production.toml:18`, `train138m.toml:26`)
and CSA/HCA carried as **P2 debt**. L must be a multiple of 3 (pattern tiling, validator).

Per-layer equations (verified against meta builds to <20 params/layer of ternary scales):

```
s = 3·d·F                      # one SwiGLU (shared or routed)
total  = L·(attn + (1+E)·s + d·E + 2·d) + 128·(32768+d) + d
active = L·(attn + (1+k)·s + d·E) [+ embed convention, §3]
attn/layer MEASURED: d512=693,815 · d768=1,430,073 · d1024=2,429,841 (meta, this session)
```

| shape | L | d (heads×64) | F=d_ffn | E | k | shared | TOTAL (meta) | ACTIVE body+router | frac |
|---|---|---|---|---|---|---|---|---|---|
| **PRIMARY** `moe3b_primary.toml` | 15 | 768 (12) | 512 | 160 | 4 | 1 | **2,876,467,413** | **111,767,957** | 3.89% |
| FALLBACK `moe3b_fallback.toml` | 15 | 768 (12) | 1024 | 80 | 2 | 1 | **2,893,237,173** | **128,541,077** | 4.44% |
| pilot MoE `pilot_moe.toml` | 15 | 512 (8) | 192 | 128 | 4 | 1 | **586,326,125** | **33,508,717** | 5.7% |
| pilot dense `pilot_dense.toml` | 15 | 512 (8) | 24832 (1 dense) | 0 | — | 0 | **586,812,255** | =total | 100% |

All totals **MEASURED** this session (`DormouseModel(load_config(...))` on meta device,
`sum(p.numel())`; configs also pass `load_config` validation). Primary split: attn
21,451,101 · shared 17,694,762 · routed 2,831,161,920 · router 1,843,214 · embed 4,292,608.
Pilot totals match within 0.083% (dense widened per `MOE-VS-DELTA.md` arm-B precedent;
no SCALING-LADDER dense shape exists as a config — ladder is arithmetic only).

Why primary k=4/F=512/E=160 over fallback k=2/F=1024/E=80 (**DECISION**, fine-grained
direction within the builder constraint): combinations C(160,4)≈2.6×10⁷ vs C(80,2)=3,160
at *less* active FFN/layer (5·1.18M=5.9M vs 3·2.36M=7.1M) — more routing choices per active
FLOP, the fine-grained argument. Honest limit: true fine-grained (expert width = shared/4…/8)
is **impossible config-only** — builder forces shared width = expert width (`moe.py:67-75`).
Surgical split plan in §7. Fallback keeps fewer experts (eager dispatch loops E per layer-step).

### 3. Active-params conventions (reported both, per brief)

Factored embed (`model/embed.py:44-47`): table `a[32768,128]` + `b[128,d]`, tied head reads
the full table per token (`project`, `embed.py:53-55`). Primary:
+embed-full ⇒ 116,060,565 (**4.03%**); +lookup-row only (128 params) ⇒ 111,768,085 (3.89%);
body-only (excl. embed/head) = 111,767,957. Spread is 4.3M (0.14 pts) — immaterial to the
3–5% band. Fallback: 132,833,685 (4.59%) / 128,541,205 (4.44%). Pilot MoE: 37,768,557 (6.44%) /
33,508,845 (5.7%) — pilot fraction drifts above 4% because attn+embed don't scale down with
expert width; stated, not hidden. Router GEMM (`d·E`/layer) counted active in all numbers.

## 4. Resources (ESTIMATE from anchors, unless tagged)

**VRAM — BLOCKER for monolithic 3B on 16GB.** Primary states: 8 B/param =
21.43 GiB + 1.62 GiB overhead (`SCALING-LADDER.md:75-77`) = **23.05 GiB vs 14.9 usable ⇒
+8.15 GiB over (1.55×)**. Minimal in-repo mitigation, EMA off (`weight_average=0`,
`config_validate.py:124-126`): 6 B/param = 17.69 GiB ⇒ still **+2.79 GiB over**. AdamW8bit
is already inside the 8/6 B accounting. No optimizer offload exists (`optim/` =
adana/eightbit/flip/muon only; no offload hits). Two-GPU DDP is bench-only
(`research/TWO-GPU-DDP.md`, `tools/ddp_bench.py`) and replicates states (no sharding) ⇒
no help. Existing staged lever: `train/freeze.py:48` (`apply` freezes named params) +
`SPARSE-35B.md` §5 staged protocol downsized (core+one expert column at a time).
**Minimal path (DECISION): rented 80GB card for any joint 3B run (23.05 GiB fits 3.4×),
or staged freeze-training locally. Monolithic local 3B: impossible today.**

**Compute.** Fwd+bwd ≈ 6·active + GQA-core term 12·seq·d·L_gqa (seq 2048; KDA core ≪,
excluded, ESTIMATE). Primary (+embed conv): 6·116.1M = 697M + core 5·12·2048·768 = 94M
⇒ ~790 MFLOP/token. Headline tok/s uses the ladder convention (6·active; measured
29.10 TFLOP/s already folds in core at same pattern/seq, ±15%):

| | local 29.10 TFLOP/s (MEASURED rate) | H100-class 250 TFLOP/s (ASSUMED, labelled) |
|---|---|---|
| 3B MoE primary (active 116.1M) | ~41,800 tok/s ≈ **3.6B tok/day** | ~359,000 tok/s ≈ **31.0B tok/day** |
| dense 3B (active = total) | ~1,680 tok/s ≈ **0.15B tok/day** | ~14,400 tok/s ≈ **1.24B tok/day** |

Eager-dispatch overhead (nonzero/index per expert per layer-step) is **NOT** in these
numbers — unmeasured at this shape; pilot probe (§6) measures it. **ESTIMATE.**

**Export.** Primary 2,876,467,413 × 2.1667/8 = **779.0 MB**; fallback **783.6 MB**
(brief formula; byte-exact file prediction needs the trainer's bits audit at launch).

## 5. Elastic top-k + aux-loss-free balancing (REQUIRED design elements)

### 5.1 Why k≥2 is forced (the inert-router trap, extended) — MEASURED probe

CPUs probe this session (`MoEFFN` directly, [4096,128] random, one backward):
E=1,k=1 ⇒ router never called (fast path `moe.py:131-151`), grad **None**;
E=8,**k=1** ⇒ grad norm **1.05e-12 ≈ 0** — renormalized top-1 weight is identically 1.0
(`moe.py:155-156`), so dL/dlogits = 0 *even with E≫1*. The 191M failure was topk=experts=1;
this builder has a second inert point at k=1. E=8,k=2 ⇒ 2.58e-6; E=16,k=4 ⇒ 1.52e-6 (init
scale, random inputs — the gate-relevant fact is **nonzero**, trained scale is the pilot's
to measure). Shared-expert-always-on + routed add (`moe.py:162-166,174-175`) is kept from
the current builder — DeepSeek-style, and it is what makes the 1+1 case's *other* defect
(router ≡1.0) fixable: with E≫k≥2 the softmax is non-degenerate and credit flows.

### 5.2 Elastic rule (exact; implementable from existing scores, ~100 lines, §7 plan)

Scores `p = softmax(router(x)/1.0)` over E (bias-free variant below). Sort desc
`p_(1)≥p_(2)≥…`; per-token count

```
k_t = min{ k ∈ [1, k_max] : Σ_{i≤k} p_(i) ≥ τ },   weights = p_(1..k_t)/Σ p_(1..k_t)
```

ONE rule, no new head; τ is the external budget knob (DECISION default τ=0.90, k_max=4 =
pilot k). Measured at init (probe above): router probs ≈ uniform ⇒ k_t ≡ k_max (dist
{4:4096}, mean k=4.00) — elastic **degenerates safely to fixed-max early** and only saves
FLOPs as the router sharpens; matched-mean-active comparisons must therefore measure
mean k_t on a *trained* net (hook `mlp.router` logits, no src edit needed for the probe).
Eager dispatch already handles variable per-token counts via `chosen==index` masks
(`moe.py:167-175`); capacity dispatch is refused in combination (validator, §7).

### 5.3 Aux-loss-free balancing — already in builder, verified

`balance_bias` buffer (`moe.py:78`); `update_balance` (`moe.py:99-116`) once per forward:
`load_e = pending_hits_e/Σ`; `bias_e += 0.001·(1/E − load_e)`, clamped ±1 — load-driven,
**no gradient, no aux loss** (the MoE path has no load-balance loss; only the separate
DeltaExperts path appends one, `model.py:912`). Selection uses `logits + bias`
(`moe.py:153`). One deviation from DeepSeek-V3 to record: gating weights here come from
the *biased* softmax (V3 uses bias-free scores for weights, bias only for selection) —
~5-line surgical fix in §7, not required for the pilot gate. Pilot gates on this mechanism:
dead experts <20%, hit-entropy reported (`expert_hits`, `moe.py:79`), router grad >0/layer.

### 5.4 Pilot arms for elastic (protocol, NOT RUN)

FIXED (k=4, as configured) vs ELASTIC (τ=0.90, k_max=4) at **matched mean active**: run
FIXED first; measure mean k_t of its trained router by logit hooks; set ELASTIC τ by
bisection on a calibration batch to hit the same mean k; scale ELASTIC steps by
`active(k_fixed)/active(mean k_t)`. Gate unchanged from brief: elastic ≥ fixed BPB at
matched mean active, both vs the dense isoFLOP gate. Elastic needs the §7 src change —
**not implemented this session** (see §7 rationale); design-only, labelled.

## 6. IsoFLOP pilot — NOT MEASURED (GPU0 held), exact queued commands

Protocol: same skeleton/data/seed/lr family as `MOE-VS-DELTA.md` (lr 6.25e-5 WSD, warmup
1%, seed 7, batch1×seq2048×pack4 = 8,192 tok/step, eval_batches 8, grad ckpt on).
Dense: 800 steps × 8,192 = 6,553,600 tok. Equal FLOPs ⇒ MoE steps =
800 × 586,812,255/37,768,557 = 800 × 15.539 = **12,432 steps** (101,842,944 tok) ✓ arithmetic.
Evals at FLOP-equivalent 200/400/600/800: dense done 200/400/600/800 (journal step = done−1);
MoE done 3108/6216/9324/12432 (config `eval_every=3108`). Ideal wall both arms ≈13.2 min at
29.10 TFLOP/s (**ESTIMATE**; MoE eager overhead unmeasured — optional 30-step timing probe
first with a scratch copy of the config pointing `out` elsewhere). Pilot VRAM ≈586M×8B =
4.37 GiB + 1.62 ≈ **6.0 GiB ⇒ fits GPU0 alone** (after the queue clears).

Precondition before each run: `nvidia-smi` shows others <2 GiB on GPU0 + gpulock claim free
(`~/.dormouse-gpu-holder`). Poll log this session: 21:xx +03, GPU0 15,679–15,733 MiB used
(≤590 MiB free), holder pid 82304 step 2,680/8,000 ⇒ ~2.5h to free. Nothing killed.

```
cd /home/sehaxe/dormouse2/train
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python -m dormouse_train.cli train --config runs/moe3b/pilot_dense.toml --steps 800
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python -m dormouse_train.cli train --config runs/moe3b/pilot_moe.toml --steps 12432
# then: read bpb/tok_s/peak_gib from runs/moe3b/pilot_{dense,moe}/run.jsonl (step=done-1);
# router stats via checkpoint probe: expert_hits entropy + dead count + per-layer router
# grad norm (one backward, heldout batch). NOT RUN - no checkpoint exists yet.
```

Gate (pre-registered, unchanged): MoE BPB@800-equiv ≤ dense+0.01 ⇒ adopt 3B shape;
worse by >0.03 ⇒ reject MoE at this scale. Elastic arm (§5.4) only after FIXED passes.

## 7. Surgical plans (src changes NOT made; exact, sized)

Tree note: `src/dormouse_train/model/moe.py` is already modified in the working tree by
other in-flight work — editing it here risks clobbering concurrent changes, and GPU0 is
blocked regardless, so both items are planned, not hacked in.

**Elastic top-k (~100 lines, 5 files; bias+threshold only, no router rewrite):**
`config.py:122-135` add `moe_elastic_tau: float = 0.0` (0=off), `moe_topk_max: int = 0`
(0⇒moe_topk) ~6 lines · `config_load.py:182-188` parse both ~6 · `config_validate.py`
near `:513` (refuse elastic+capacity) and `:780` (0<τ<1, k_max≥1) ~12 ·
`moe.py:37-49` store fields ~3 · `moe.py:153-156` sorted-cumsum mask replacing fixed
topk (weights masked+renormalized, chosen padded weight-0; eager loop `:167-175` unchanged)
~30 · `moe.py:183` count Σk_t into existing `moe_route` counter ~4 · tests in
`tests/test_moe_dispatch.py` (τ extremes, mean-k, grad>0) ~40. <150 lines but 5 files +
dirty-tree risk ⇒ plan, per amendment's own threshold logic applied to file count.

**True fine-grained experts (~25 lines):** `moe.py:67-75` accept `expert_ffn` distinct
from shared `d_ffn`; `block.py:162-173` pass `config.moe_expert_ffn`; config key
`moe_expert_ffn=0` (0⇒d_ffn) in `config.py`/`config_load.py`/`config_validate.py`.
Enables shared F=2048 + experts F=256/k=8 variants; primary above does not need it.

**V3 weightScores fix (~5 lines, optional):** `moe.py:153-156` compute weights from
bias-free softmax, selection from biased logits.

## 8. Updated verdict: can this MoE plausibly beat dense-3B at isoFLOP?

**Plausible but unproven — gate pending, do not adopt yet.** For: the two measured local
MoE failures were defective instruments, both now designed out and probe-verified —
(1) inert router (k=1 renorm ⇒ grad 0, `moe.py:155-156` + probe §5.1; design uses k=4),
(2) capacity dispatch computing all experts (equal-FLOPs dense in disguise; design uses
eager sparse compute). Aux-free balancing already ships in the builder (§5.3). Against:
every *live-router* MoE measurement in this repo is still negative (−0.0011 BPB,
`ROUTER-INERT.md` §2), router grads at init are ~1e-6 (three orders below FFN grads in
the delta probe, `MOE-VS-DELTA.md:134-136` — different module, same warning), and ternary
tax per expert at shard-scale tokens is unmeasured (`SPARSE-35B.md:305-307`). Elastic
top-k is a reasonable post-sharpening saving with a safe at-init degenerate point
(§5.2), but its BPB effect is unmeasured anywhere in-repo. **Decision rule stands:**
run §6 when GPU0 frees (~2.5h); adopt only on BPB ≤ dense+0.01 at equal FLOPs with
router grad >0 in all layers and dead experts <20%; elastic arm only after FIXED passes.

## Appendix: reproduction (this session, CPU/meta only)

```
cd /home/sehaxe/dormouse2/train
CUDA_VISIBLE_DEVICES= .venv/bin/python /tmp/opencode/moe3b_shapes.py        # candidate grid (2 meta builds exact)
CUDA_VISIBLE_DEVICES= .venv/bin/python /tmp/opencode/moe3b_router_probe.py # k=1 inert proof + elastic-at-init sim
# primary/pilot meta-builds: DormouseModel(load_config("runs/moe3b/<cfg>.toml").model) under torch.device("meta")
```
Scratch scripts in `/tmp/opencode/`; repo writes = this file + 4 configs. No src edits, no commit.

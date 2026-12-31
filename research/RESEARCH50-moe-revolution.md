# MoE revolution: fine-grained + shared + aux-free at 3B total, 3-5% active

2026-12-13. Researcher R04. Inputs read in full: `research/ROUTER-INERT.md`,
`research/MOE-VS-DELTA.md`, `research/MOE3B.md`; builder `src/dormouse_train/model/moe.py`.
Tags: **MEASURED** (local file:line or primary paper), **ESTIMATE** (arithmetic from
measured anchors), **PREDICTION** (falsifiable, pre-registered in §4), **DECISION**.

## 0. Bold thesis

**Thesis.** At 3B total params the scarce resource is FLOPs, not parameters. A
live-router MoE at 3-5% active buys ~25x parameters per FLOP, and at isoFLOP it
beats widened dense. Every MoE failure measured in this repo was an instrument
failure, not an architecture failure: a router whose gradient is identically zero
(`ROUTER-INERT.md` §1), a `k=1` renormalisation that is inert at any `E`
(`MOE3B.md` §5.1), and an eager dispatch that cost x1.5-2 step time for -0.0011 BPB
at 191M (`ROUTER-INERT.md` §2). None of those instruments measured MoE. The
fine-grained + shared + aux-free design (§2) is the first configuration in this
repo that is simultaneously live, sparse in compute, and backed at our exact
scale by a primary: Wang et al. validate loss-free balancing on MoE models with
up to 3B parameters trained on up to 200B tokens, with better validation loss
and better load balance than auxiliary-loss balancing [2].

**PREDICTION (falsifiable, §4 gates).** Config-only pilot MoE (586M total,
5.7% active body) beats the equal-total widened dense at isoFLOP by >=0.03 BPB
at 4,000-step-equivalent (definitely >=0.05 if the thesis is right), with the
routing-liveness invariant (§3) passing in every layer. If a *live* router
loses by >0.03 BPB at that budget, the thesis is rejected for this scale and
ternary regime, and widened dense stands (`MOE-VS-DELTA.md` §7: B 3.1078 beat
A 3.6053 by 0.4975, C 3.5774 lost too).

### Primary isoFLOP evidence (all numbers from the papers, not extrapolated silently)

| source | regime | isoFLOP / efficiency claim WITH numbers |
|---|---|---|
| Krajewski et al., Scaling Laws for Fine-Grained MoE, ICML 2024 [5] | scaling-law fit, budgets 1e18-1e26 FLOPs | Compute-optimal MoE at 1e20 FLOPs matches dense trained with **20x** the budget; >**40x** beyond 1e25. Optimal granularity G=8 at 2.95e18 FLOPs (loss 3.133), G=16 at 1.93e20 (2.491), G=32 at 6.46e21 (2.076) — Table 2. Expert-width = dense-FFN/G is "almost never optimal" at G=1. |
| Abnar et al., Parameters vs FLOPs, 2025 [4] | isoFLOP surfaces, sparsity 0-98%, total 294M-26B | At fixed compute, loss decreases as sparsity increases (holdout MSE 0.0001 for the surface fits); compute-optimal *total* params rise and *active* params fall as budget grows. **Caution:** on reasoning tasks sparser models do worse at equal perplexity. 95-97% sparsity (our band) is the edge of what was tested (98%). |
| Dai et al., DeepSeekMoE, ACL 2024 [1] | 2B / 16B / 145B controlled ablations | 2B DeepSeekMoE (1 shared + 63 routed, 1+7 activated) matches GShard 2.9B = **1.5x** expert params and compute. 16B matches LLaMA2 7B dense at ~40% compute. Shared-count 1/2/4: Pile loss 1.808/1.806/1.811 (flat). **Disabling the shared expert** (same compute, +1 routed): Pile 1.808 -> **2.414**. |
| Muennighoff et al., OLMoE, ICLR 2025 [3] | 1.3B active / 6.9B total, 5.1T tokens, design ablations at ~130B tokens | Granularity 8 experts/top-1 -> 32/top-4: **~+10%** HellaSwag and MMLU; -> 64/top-8: only +1-2% more (diminishing). MoE trains ~2x faster than dense at equal *active* params. **Contradiction:** 1 shared expert slightly *hurts* at 32 experts/top-4 (combinations C(32,4)=35,960 -> C(31,3)=4,495), so OLMoE ships no shared expert. |
| Wang et al., Auxiliary-Loss-Free Balancing, 2024 [2] | 1B on 100B tok, 3B on 200B tok | Loss-free (per-expert bias, no interference gradient) beats aux-loss on validation loss *and* balance (max-violation) at both scales. This is our scale. |
| DeepSeek-V3 report, 2025 [6] | 671B total / 37B active (5.5%), 256 routed top-8, 1 shared, intermediate 2048 | Ablation (same data/arch, aux-loss removed, bias added): Pile BPB small MoE (15.7B/2.4B, 1.33T tok) 0.727 -> **0.724**; large (228.7B/20.9B, 578B tok) 0.656 -> **0.652**. gamma=0.001 for 14.3T tok, then 0 for last 500B; residual sequence balance alpha=1e-4. |

Reconciliation of the shared-expert contradiction [1] vs [3]: shared hurts when
the routed pool is small (OLMoE: combos collapse 8x). It is existential when the
pool is fine (DeepSeekMoE: disabling it costs +0.6 Pile loss). Our design has
C(E,k) >= 2.6e7 even in the config-only fallback and 2.5e15 in the fine-grained
shape, i.e. on the DeepSeek side of that boundary. Stage 2 of the pilot (§4)
tests this directly instead of assuming it.

Discounts applied to the thesis, stated up front: (a) Krajewski's fit starts at
2.95e18 FLOPs; our pilot runs at 2.3e16-1.15e17 FLOPs, **below** the fitted range,
so the 20x figure does not transfer literally — hence the modest >=0.03 BPB
prediction, not a loss-ratio claim. (b) Abnar's reasoning caveat means BPB alone
cannot be the adoption gate at 95%+ sparsity; §4 adds a downstream spot-check
requirement. (c) Every live-router measurement in this repo is still negative
(-0.0011 BPB, `ROUTER-INERT.md` §2); the prior is against us until Stage 1 runs.

## 1. Postmortem: what actually died, and the two inert points

1. **E=1, k=1** (`ROUTER-INERT.md` §1, MEASURED): softmax over one logit is the
   constant 1.0; `router.weight.grad` norm exactly 0.0 in 12/12 blocks while
   expert grads are 6.88-32.48; output bit-identical after
   `router.weight ~ N(0, 10^2)`. `update_balance` load is 1.0 on the single
   expert, so `balance_bias` never moves. The model still trained (two real
   FFNs) and looked fine — that is why it survived 38,000 steps.
2. **k=1 at any E** (`MOE3B.md` §5.1, MEASURED probe this repo): E=8, k=1 gives
   router grad norm 1.05e-12 ≈ 0, because renormalised top-1 weight is
   identically 1.0 (`moe.py:155-156`). E=8,k=2 -> 2.58e-6; E=16,k=4 -> 1.52e-6
   (nonzero at init; trained scale is the pilot's to measure). **Rule: k>=2 is
   forced for any run that claims to be MoE.**
3. **The fallback is renamed, not MoE.** At E=k=1 the builder now has an exact
   fast path (`moe.py:131-151`: shared+expert, router untouched, grad None).
   That path is a legitimate `ffn2`; calling it MoE is the lie
   (`ROUTER-INERT.md` §3). §3's invariant refuses it by config name.

Local scoreboard the design must beat: widened dense B **3.1078 BPB@800**
(191M, equal params), inert A 3.6053, delta C 3.5774 (`MOE-VS-DELTA.md` §6-7).

## 2. Working design: 3B total, ~4% active (spec sheet)

Builder truth (MEASURED, `moe.py:67-76`, `MOE3B.md` §2): shared and every routed
expert are full `SwiGLU(d, d_ffn)` at the *same* width; router
`Linear(d, E, bias=False)`; `balance_bias` update already ships aux-free
(`moe.py:99-116`, step 0.001 x (1/E - load), clamp ±1, no gradient).

**Shape PRIMARY-FG** (true fine-grained; needs the ~25-line `moe_expert_ffn`
split in `MOE3B.md` §7 — shared width distinct from routed width):

| field | value | note |
|---|---|---|
| layers / d_model / attn | 15 / 768 (12 heads) / existing 2:1 kda:gqa pattern | CSA/HCA kinds do not exist in builder (`MOE3B.md` §2); P2 debt, not faked |
| shared expert | 1 x SwiGLU width **512** | 20% of active FFN width (DeepSeekMoE ratio 1:3-1:7; V3: 1 of 9 expert-widths) |
| routed experts | **320** x SwiGLU width **256** | granularity G = active-FFN-width/expert-width = 2560/256 = **10** (Krajewski optimal G=8 at 2.95e18 FLOPs; our 2B-token budget is 1.41e18 FLOPs, §5) |
| routing | top-**8** of 320, combinations C(320,8)=2.5e15 | vs C(160,4)=2.6e7 config-only fallback |
| TOTAL | **2,878,303,831 ESTIMATE** (arithmetic; meta-build required pre-flight) | config-only fallback MEASURED 2,876,467,413 (`MOE3B.md` §2) |
| ACTIVE body+router | **113,611,095 ESTIMATE = 3.95%** | +embed (tied head reads full factored table) 117,903,703 = **4.10%** — inside 3-5% under both conventions (`MOE3B.md` §3) |
| export | ~779 MB ESTIMATE @2.1667 bits/param (ladder anchor) | byte-exact needs trainer bits audit at launch |
| dispatch | eager dropless for pilot; capacity (fixed slots, `moe.py:186-192`) only after parity test at this grain | eager Python loop over E (`moe.py:168-175`) is the known overhead risk |
| scoring | selection on `s_i + b_i`, weights from **bias-free** `s_i` renormalised over selected | V3 rule [6]. Current builder weights from the *biased* softmax (`moe.py:153-156`) — the ~5-line fix in `MOE3B.md` §7. One variable: lands with the Stage-2 split, not Stage 1 |
| balancing | existing `balance_bias` (proportional step 0.001), **frozen at 90% of steps** | V3 freezes gamma for its last 500B/14.8T tok [6]; ours is proportional, V3's is sign-step — recorded deviation, same controller role |
| elastic top-k | **deferred to Stage 3** | tau=0.90/k_max design exists (`MOE3B.md` §5.2, degenerates to fixed-max at init); not in the decisive pilot — one variable at a time |

Tokens per expert at the §5 budget (2B tokens): 2e9 x 8 / 320 = **50M
assignments/layer/expert** (ESTIMATE). The ternary tax that is unmeasured at
shard scale (`MOE3B.md` §8) is at least fed enough tokens to measure.

## 3. Routing-liveness invariant + `verify/` checker (normative)

A run may be called MoE only while **ROUTING-LIVENESS** holds in every MoE
layer. Any violation invalidates the run's BPB regardless of value — this is
the exact failure that let the 191M run look healthy for 38,000 steps.

| # | condition | threshold |
|---|---|---|
| L1 | config: E>=8 and k>=2 (k=1 or E=1 allowed only under a non-MoE name, e.g. `ffn2`) | validator refusal, not a warning |
| L2 | router gradient live: one backward on a held batch gives `router.weight.grad` with nnz>0 and finite, every layer | pre-training (step 0) and at every eval checkpoint; magnitude reported, >0 is the gate (init scale ~1e-6 per `MOE3B.md` §5.1) |
| L3 | output sensitivity: replacing router weights with N(0,10^2) changes output (maxdiff>0) | the exact inverse of `tests/test_router_inert.py:44-59`; a live router *must* fail inertness |
| L4 | usage: dead experts (hits < 0.2 x mean hits) <= 20% per layer; max load <= 3x mean after warmup (step>=500-equiv); hit entropy H/log E reported | from `expert_hits` (`moe.py:79`), counted over the eval window |
| L5 | balancer alive: balance_bias norm > 0 after updates and <=10% of experts saturated at clamp ±1 | catches the E=1 second inert path (`ROUTER-INERT.md` §1) |
| L6 | counter agreement: sum(`expert_hits`) == `moe_route` counter == tokens x k per layer | catches the shared-only fast path silently routing 0 |

**Checker: `verify/routing_liveness.py`** (new; pattern follows
`verify/sparse_mass_oracle.py`: standalone script, analytic anchors not golden
values, JSON rows, exit 2 on gate failure).

- `--selftest` anchors: (a) zero router -> uniform probs, analytic hit mass;
  (b) one-hot router -> deterministic choice, analytic renormalised weights;
  (c) **negative control: E=1,k=1 and E=8,k=1 must FAIL L1/L2** — the checker
  proves it can detect a dead router before it is trusted to pass a live one;
  (d) expert-permutation equivariance: permuting experts+router rows+bias
  together leaves output bit-identical (catches gather/index bugs).
- `--checkpoint CKPT --batch NPZ`: per-layer rows `{grad_norm, grad_nnz,
  dead_frac, entropy_norm, load_max_ratio, bias_l2, bias_sat_frac,
  hits_sum, counter, sensitivity}`; exit 2 if any of L2-L6 fails.
- Unit twin: `tests/test_routing_liveness.py` in the style of
  `tests/test_router_inert.py` (live E=8,k=2 contrast vs dead E=1,k=1 / E=8,k=1).
- Gate timing: step 0 (before any GPU training time is spent), every eval
  checkpoint, and final. A BPB number without a passing checker row is
  reported as UNMEASURED, not as a result.

## 4. Decisive pilot (stage-gated, pre-registered)

Existing config-only arms (`runs/moe3b/pilot_{dense,moe}.toml`, meta-verified
`MOE3B.md` §2): dense total 586,812,255; MoE total 586,326,125, shared=routed
width 192, E=128, k=4, active body 33,508,717 (5.7%), +embed 37,768,557 (6.44%
— pilot drift above the 3B band stated in `MOE3B.md` §3, because attn+embed
do not scale down with expert width).

**Stage 0 (CPU, ~30 min, blocks everything).** Meta-build both arms; grad probe
+ liveness checker selftest and step-0 checkpoint pass; 30-step timing probe
measures eager overhead (unmeasured at this shape, `MOE3B.md` §4).

**Stage 1 (GPU, config-only, no src edits).** IsoFLOP with the embed-convention
pre-registered (`MOE3B.md` §6; tied head reads the full factored table):
dense 800 steps x 8,192 tok = 6,553,600 tok = **2.31e16 FLOPs**; MoE steps =
800 x 586,812,255 / 37,768,557 = **12,432 steps** (101.8M tok). Evals at
FLOP-equivalents 200/400/600/800 (MoE done 3108/6216/9324/12432).
**Pre-registered extension:** if |MoE-dense| <= 0.03 BPB at 800-equiv
(inconclusive), extend both to 4,000-equiv (32.8M dense tok, 62,148 MoE steps,
1.15e17 FLOPs, ~66 min/arm ideal at the measured 29.10 TFLOP/s ladder rate)
before any verdict. No verdict at intermediate evals.
Queued commands are in `MOE3B.md` §6 verbatim (GPU0 was held ~2.5h at last poll;
nothing killed).

Adoption gates — **all** required:

| gate | pass | thesis reading |
|---|---|---|
| G-BPB | MoE <= dense + 0.01 at final equiv (`MOE3B.md` pre-registered) | adopt shape; **confirmed** if <= dense - 0.05 at 4,000-equiv; **rejected** if > dense + 0.03 with liveness passing |
| G-LIVE | ROUTING-LIVENESS (§3) all layers, step 0 and final | fail => instrument bug, BPB invalid, fix and rerun Stage 0 |
| G-SPEED | MoE wall overhead <= 1.25x isoFLOP ideal from journal tok/s | fail => dispatch problem (capacity redesign), *not* architecture rejection — the two failures are kept separate this time |
| G-FIT | peak VRAM <= 14 GiB (pilot est. ~6.0 GiB, `MOE3B.md` §6); export bits audit within budget | — |
| G-REASON | downstream spot-check (Abnar caution [4]): MoE not >2 pts worse than dense on the repo's reasoning eval at equal BPB | fail => cap sparsity for the 3B shape (raise k / lower E) even if BPB passes |

**Stage 2 (only if Stage 1 passes).** True fine-grained arm M2, matched active
FFN/layer to M1 (1.474M): shared width 384, routed width 96, E=254, k=6
(ESTIMATE total 587,288,377, C(254,6)=3.5e11 vs M1 C(128,4)=1.07e7), plus the
V3 bias-free-weights fix, plus a no-shared ablation (E=129, k=5, shared=0,
same 5 active widths). Steps recomputed from meta-build actives by the same
embed-convention ratio. PREDICTION: M2 beats M1 by >=0.02 BPB, and shared
beats no-shared by >=0.02 (DeepSeek side of the [1]/[3] contradiction at
C(E,k) >= 1e7). Stage 3 elastic top-k only after Stage 2 (`MOE3B.md` §5.4
matched-mean-k protocol).

**Falsification.** Live router + isoFLOP loss >0.03 BPB at 4,000-equiv =>
MoE rejected at this scale/regime; widened dense is the 3B FFN and this file
becomes the postmortem. Liveness failure => no architecture conclusion drawn.

## 5. 3B execution constraints (no monolithic local run)

- **VRAM BLOCKER (MEASURED anchors, `MOE3B.md` §4):** 3B states = 23.05 GiB
  (8 B/param) vs 14.9 GiB usable (1.55x over); EMA off = 17.69 GiB, still over.
  Minimal paths, ranked: rented 80GB card (fits 3.4x), staged freeze-training
  (`train/freeze.py` + `SPARSE-35B.md` protocol downsized), optimizer offload
  (new code, unmeasured). Two-GPU DDP replicates states — no help.
- **Budget:** 2B tokens x 6 x 117.9M active = **1.41e18 FLOPs ESTIMATE**
  (~17 tok/active-param, near Chinchilla for the active size; total-param
  capacity is what sparsity buys). Local 29.10 TFLOP/s ideal = 13.5h (if VRAM
  existed); H100-class assumed 250 TFLOP/s = 1.6h. Both labelled ESTIMATE.
- Export ~779 MB at 2.1667 bits/param: the 3B model ships smaller than most
  1B fp16 checkpoints. Capacity is cheap; FLOPs and states are not — that asymmetry
  is the whole design.

## References

Local: `research/ROUTER-INERT.md` (inert proof, §2 prior MoE evidence),
`research/MOE-VS-DELTA.md` §6-7 (BPB scoreboard), `research/MOE3B.md` §2-6
(shapes, k=1 probe, pilot protocol, VRAM), `src/dormouse_train/model/moe.py`
(lines cited inline), `tests/test_router_inert.py`, `verify/sparse_mass_oracle.py`
(checker pattern), `tests/test_moe_dispatch.py` (eager/capacity parity harness).

[1] Dai et al. DeepSeekMoE: Towards Ultimate Expert Specialization in MoE LMs.
ACL 2024. arXiv:2401.06066. Fine-grained segmentation (mN experts, mK activated)
+ shared expert isolation; 2B matches GShard 2.9B; shared ablation Pile 2.414.
[2] Wang et al. Auxiliary-Loss-Free Load Balancing Strategy for MoE. 2024.
arXiv:2408.15664. Bias-only balancing; validated 1B/100B tok and 3B/200B tok.
[3] Muennighoff et al. OLMoE: Open Mixture-of-Experts Language Models. ICLR 2025.
arXiv:2409.02060. Granularity +10% (8x1->32x4) then +1-2% (64x8) at ~130B tok;
shared slightly worse at 32/top-4; no shared expert shipped.
[4] Abnar et al. Parameters vs FLOPs: Scaling Laws for Optimal Sparsity for MoE
LMs. 2025. arXiv:2501.12370. IsoFLOP sparsity surfaces 0-98%; reasoning caution.
[5] Krajewski et al. Scaling Laws for Fine-Grained Mixture of Experts. ICML 2024.
arXiv:2402.07871. Granularity law G; 20x dense-budget equivalence at 1e20 FLOPs;
optimal-G table cited in §0.
[6] DeepSeek-AI. DeepSeek-V3 Technical Report. 2025. arXiv:2412.19437. 671B/37B,
256 routed top-8 sigmoid + aux-free bias (gamma 0.001 -> 0, alpha_seq 1e-4);
aux-loss ablation Pile BPB 0.727->0.724 and 0.656->0.652.
[7] Shazeer et al. Outrageously Large Neural Networks (GShard lineage). 2017.
arXiv:1701.06538. Top-k routing origin; ~1.5% of FLOPs to compute (context for [1]).

## Appendix: Stage 0 probe results (2026-12-13, CPU, `tools/moe_stage0_probe.py`)

Load gate 33.4 (<50) at start, 4 threads, wall 441.7 s. No src edits, no commit.

**Build method (MEASURED).** wt-v3 builder forces shared width = routed width
(`block.py:143-154`), so PRIMARY-FG (shared 512 / routed 256) is not
config-expressible. Meta-built the builder-true nearest (F256 E320 k8, shared 256)
on CPU meta device = 2,869,469,973; PRIMARY-FG total = that + 15·(3·768·512 −
3·768·256) = **2,878,317,333 ESTIMATE** (spec §2 claim 2,878,303,831; Δ+13,502 =
0.0005%, attn-residual terms). Active body+router **113,624,595 ESTIMATE** (spec
113,611,095). Cross-check: builder primary F512 E160 k4 meta = 2,876,467,413,
exact vs `MOE3B.md` §2.

**Router liveness (REAL analogue, labelled).** Meta tensors carry no grad values,
so liveness ran on 15 replica layers from wt-v3 `SwiGLU` (MoEFFN-mirror forward,
shared 512 / routed 256, E=32 k=8 d768, 1024 tok/layer, loss=mean(out²)):
router grad norm min **4.79e-6** / max 5.20e-6, >0 in 15/15 layers (nnz full);
dead frac **0.0** (0/480; hits min 215 vs mean 256); sensitivity min maxdiff
**0.053** >0 in 15/15. Limits: at-init random inputs, E=32 not 320, independent
layers not a trained stack — this proves no inert point at these widths, not
trained balance.

**Timing (ESTIMATE, arithmetic shown).** CPU analogue fwd+bwd 0.08047 s/token
(one timed repeat/layer, load ~33): ×101,842,944 Stage-1 pilot tokens
(12,432×8,192) = 2,276 h CPU-analogue — not a GPU prediction. GPU ladder
arithmetic (`MOE3B.md` §6 anchor): 101,842,944×6×37,768,557 = 2.31e16 FLOPs
÷ 29.10 TFLOP/s = 793 s ≈ 13.2 min ideal wall, eager overhead still unmeasured.

**VRAM accounting (arithmetic).** Drivers 2 (bf16 weights) + 2 (grads) +
2 (Adam8bit) + 2 (bf16 EMA shadow) = 8 B/param as-configured, 6 B EMA-off
(`SCALING-LADDER.md` §3). FG monolithic: 2,878,317,333×8 B = 21.45 GiB +
1.62 GiB overhead = **23.07 GiB vs 14.9 usable (1.55× over)**; EMA-off 17.70 GiB,
still over. Staged ≤8.5 GiB/stage claim (`RESEARCH50-staged-moe.md` §2, recomputed
for FG): Stage B 16 expert columns = 7.51 GiB, Stage C core = 7.33 GiB,
max 46 expert columns/stage under 8.5 GiB — claim holds arithmetically.

**Stage 0 gates: PASS** (liveness 15/15, dead <20%, sensitivity >0, timing
recorded). Readiness: Stage 1 config-only pilot (586M, builder-expressible) is
ready pending a free GPU; PRIMARY-FG 3B additionally needs the `MOE3B.md` §7
`moe_expert_ffn` split (src change, not made here) and a staged/rented VRAM path.

## Builder split implemented (2026-12-13, wt-v3, uncommitted)

`MOE3B.md` §7 true-fine-grained split, implemented in the integrated tree
`/home/sehaxe/dormouse2/wt-v3` (no commit). Mechanism (~18 lines, builder only;
`MoEFFN.forward` untouched, no new host read): `config.py` adds
`moe_expert_ffn: int = 0` (0 => routed width = `d_ffn`); `config_load.py` needs
no edit (field-driven parser) and was not touched; `config_validate.py` refuses
negative values (ValueError) and `moe_expert_ffn > 0` without `moe_experts > 0`
(LoudError, the silent-dense-drop case); `model/moe.py` accepts keyword
`expert_ffn: int = 0` (0 => `d_ffn`, resolved and stored as `self.expert_ffn`,
negative refused) and builds `experts_list` at that width while `shared` stays
at `d_ffn`; `model/block.py` passes `expert_ffn=config.moe_expert_ffn`. Semantics
are the spec's: `d_ffn` is the shared width, `moe_expert_ffn` the routed width.
§7 defines no LoudError for shared != routed (that mismatch is the feature);
the two guards above are the only new refusals.

**Meta totals (MEASURED, CPU meta device, 2 threads).** PRIMARY-FG
(L15 d768, shared 512, routed 256, E320, k8, +1 shared) meta-builds for the
first time as a config: total **2,878,317,333** — exactly the Stage 0 probe
estimate (builder-true F256/E320 meta 2,869,469,973 + 15·3·768·(512-256)).
Against the §2 spec claim 2,878,303,831 the delta is **+13,502**, now explained
bucket by bucket: factored-block `.scale` extras (shared +42, routed +13,440),
router +14, measured attention 21,451,101 vs the table's ...095 (+6); the spec
arithmetic counted only 3·d·F per expert. Active body+router, counted from the
built model (per block: all non-routed params incl. block norms 23,040, plus
k=8 routed experts at real factored size; excl. embed/final norm), is
**113,634,533** (spec 113,611,095; delta +23,438 = norms 23,040 + scale/attn/
router extras 398; probe estimate 113,624,595). State-dict sample (block 0):
`blocks.0.mlp.shared.gate.weight (512,768)` / `down.weight (768,512)` vs
`blocks.0.mlp.experts_list.0.gate.weight (256,768)` /
`experts_list.319.down.weight (768,256)` — distinct names, distinct shapes.

**Regression (pre-change totals recorded before edits, same builder).**
Builder-primary config (`moe3b_primary.toml` shape, E160 k4 F512): total
**2,876,467,413 exact**, state-dict keys/shapes identical to pre-change.
Shipped `configs/train138m.toml` (E1 k1): **191,351,292 exact**, keys identical.
Default `moe_expert_ffn=0` is bit-for-bit the old equal-width build.

**Liveness rerun (≤2 threads, 36 s for the analogue).** Probe script's E32
replica `liveness()` rerun: router grad >0 and nnz full in **15/15** layers
(min 4.64e-6), dead frac 0.0, sensitivity min 0.056. Real-builder subset (actual
split `MoEFFN`, shared512/routed256 E32 k8, layers 0/7/14): grad 4.80–4.94e-6,
nnz 24576/24576, 3/3. No inert point at these widths, as at Stage 0.

**Tests.** New `tests/test_moe_split.py`: 9 passed (meta totals primary/FG/
shipped, active buckets 113,634,533 FG / 111,791,165 primary, split shapes,
capacity dispatch, negative/orphan refusals, default-equal-widths keys).
Adjacent `test_router_inert` + `test_moe_dispatch` + config suites: 143 passed.
Ruff check/format and mypy clean on all touched files.

**Readiness.** Stage 0 blocker removed: PRIMARY-FG is now config-expressible
(`d_ffn=512, moe_expert_ffn=256, moe_experts=320, moe_topk=8`) and meta-verified.
Stage 1 config-only pilot (586M) remains ready pending a free GPU, unchanged.
PRIMARY-FG 3B monolithic still needs the staged/rented VRAM path (23.07 GiB vs
14.9 usable, appendix above) — the split removes the expressibility blocker,
not the memory one. Re-debug on the FG shape can proceed config-only.

## RE-DEBUGGER B (scope/defaults) — moe_expert_ffn split (2026-12-13)
Verdict: PASS B-moesplit.
1. Scope vs 07d87ea in wt-v3: named tracked diff = config.py+config_validate.py+model/block.py+model/moe.py only; recount 16+/2- (1/0, 8/0, 1/0, 6/2) = mechanism claim; tests/test_moe_split.py untracked 212l excluded from mechanism count.
2. Parallel dirty (excluded): train/steering.py 1+/1- (allow_pickle=False), untracked openspec/, v3/, tests/test_cli_lazy_dispatch.py 84l.
3. Forward untouched: moe hunks @@-27 doc, -46 sig, -53 guard, -62 __init__ body (now 49,57-58,68,71); block @@-151 builder call; config @@-72 field; validate @@-717 validate(); forward def moe.py:115 (+_counts:83,_forward_capacity:159) no hunk lines.
4. Defaults: config.py:75 `moe_expert_ffn:int=0`, moe.py:49 `expert_ffn:int=0`, single resolution moe.py:68 `int(expert_ffn) or int(d_ffn)` -> self.expert_ffn used only for experts_list:71, shared stays d_ffn.
5. Omitted=>0: no configs/*.toml sets it; config_load.py diff vs 07d87ea =0 lines, field-driven _build (dataclasses.fields, omitted-with-default falls through to dataclass default, no LOADER_DEFAULTS moe entry), so shipped configs load 0.
6. Host reads: grep of added diff lines for `.item(`/`.cpu(`/`float(` = NONE (int() at moe.py:68 is on Python ints in __init__).
7. Spot gates: ruff check + format --check clean and mypy clean on 4 touched src files (+test ruff); no tests rerun in this scope pass.

## Re-debug A (semantics/totals), 2026-12-13, wt-v3 read-only, threads<=2

- Tests rerun: `tests/test_moe_split.py` 9/9 pass (172 s). Adjacent, my composition `test_router_inert`(2)+`test_moe_dispatch`(3)+`test_config`(79)+`test_config_keys`(137)+`test_config_budget`(35)=256: 244p/6f/6s; excluding budget file 221/221 pass. All 6f+6s are `test_config_budget.py:172` data-exists (wt-v3 has no data bins; environmental, pre-existing, untouched by diff). Fixer "143" is not reproducible from named files in this tree (closest 2+3+137=142); `test_config_m8`(194) excluded by me. LOW (reporting).
- Meta totals own: PRIMARY-FG **2,878,317,333** exact; builder-primary **2,876,467,413** exact; shipped `train138m.toml` **191,351,292** exact. Diff lines spot-checked: `config.py:75`, `model/moe.py:49,68`, `model/block.py:154`, `config_validate.py:720-727`; forward untouched.
- Active FG own **113,634,533** exact (spec 113,611,095; delta +23,438 = block norms 23,040 [non-attn norm bucket; attn-internal norms sit inside measured attn] + scales 392 [shared 42 + router 14 + active experts 336] + attn residual 6 [measured 21,451,101 vs 15x1,430,073=21,451,095]). Total delta vs spec +13,502 = shared scales 42 + routed scales 13,440 + router 14 + attn 6; I counted the same scale buckets. Arithmetic closes.
- Keys own meta: `shared.gate.weight (512,768)` vs `experts_list.319.down.weight (768,256)` as claimed; shipped (395 keys) and primary (14,330 keys) default-vs-explicit `moe_expert_ffn=0` state_dict keys/shapes identical.
- Liveness own REAL split `MoEFFN` (not replica; E32 k8, shared512/routed256, d768, 512 tok): layers 0/7/14 router grad 7.02e-6/6.63e-6/6.74e-6, nnz 24576/24576 all. Stage0 probe script not rerun (hardcodes 4 threads); chose the real-split option per brief.
- Validation own probes: `moe_expert_ffn=-1` ValueError (`config_validate.py:720`, also `model/moe.py:57`); orphan `>0` without experts LoudError (`config_validate.py:722`) with eager dispatch, but shipped capacity dispatch raises the earlier ValueError at `config_validate.py:463` first (still refused, less specific message). LOW.
- Verdict: **PASS (A-moesplit)** — totals, active bucket, keys, liveness, validation all reproduce exactly; only LOW reporting/ordering notes above.

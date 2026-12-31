# Super-adaptive model: one per-token budget, allocated by the model

Date: 2026-12-12. **Design only.** No code, no training, no commit was made for
this document, and no claim below says adaptivity works. The running
adaptive-loops prototype has no verdict file yet (`research/ADAPTIVE-LOOP.md`
absent at read time); this design is pending that verdict.

Evidence tags, used throughout: **MEASURED** (number on disk, file:line),
**DECISION** (judgment made here), **ASSUMED** (stated shape, not measured),
**UNKNOWN/PENDING** (no measurement yet; owner named).

## Sources read

- `research/FRONTIER-IDEAS.md` — top-5 ranked (lines 389–398): 1 MoR on loops,
  2 MTP heads, 3 RLVR/GRPO, 4 MoBA block-sparse attention, 5 TTT-Linear.
  This design uses #1 and #4 as budget subsystems; #2/#3/#5 are out of scope.
- `research/NEXT-MODEL-ARCH-v2.md` (D1–D12, §2 param sum, §6 amendment v2.1).
- `research/INFINITE-CONTEXT.md` — three-tier stream design; both pre-stated
  gates fail on available evidence (lines 18–26).
- `research/GQA-SHARP.md` — the decisive GQA rerun: **0 of 4 GQA layers pass**
  mass ≥0.99 and relerr ≤0.01 at ≤10% scan, under both RoPE continuations
  (lines 12–18, 177–183). **MEASURED.**
- `research/NEXT-MODEL-GATES.md` — watchdogs W1–W6 (lines 81–86), P4/P5
  counter gates (lines 46–47), §4 five-gate ablation protocol (lines 99–119).
- `research/SELFHPARAMS-REFUTED.md` — learned hyperparameters collapse:
  `loop_loss_weight` 0.5→0.05 floor, +0.028 BPB worse (lines 21, 26–29).
  **MEASURED.**
- `research/ROUTER-INERT.md` — one-expert router: softmax over 1 element is
  constant 1.0, router grad exactly 0 in 12/12 blocks, output bit-identical
  after 500× weight randomisation (lines 12–16, 25–26). **MEASURED.**
- `tools/adaptive_loop_proto.py` — **exists on disk** (checked 2026-12-12,
  451 lines; landed during this session). Cited for its design only: ACT-style
  hazard halting `p_t = sigmoid(router(h_t))`, `L = Σ w_t·CE_t + λ·E[passes]`
  with λ a fixed external constant swept {0.01, 0.02, 0.03}, zero-init router.
  **No results are claimed from it** — no `research/ADAPTIVE-LOOP.md` exists.
- `research/ELASTIC-LOOP.md` — results section is literally `TBD` (lines 51–57).
- `research/SCALING-LADDER.md` — **absent** at read time. §5 therefore uses an
  ASSUMED 350M shape and flags it.
- Existing code surface (MEASURED by tests): `tests/test_adaptive.py` pins a
  MoR router with BCE balance loss reaching the router grad (lines 162–171,
  240–253) and a MoD router with capacity rounding (lines 58–74). These are
  starting points, not evidence that routing helps BPB.

---

## 1. Unified budget

**DECISION — unit.** Budget `B` is in **MFLOP-equivalents per token, forward
pass only**. 1 MAC = 2 FLOPs. Costs are counted in dense-equivalent FLOPs
(ternary/native-lowbit ops charged at dense rate) so the budget is
hardware-independent; wall-clock tok/s is always reported separately (§3),
because measured IVF wall already contradicts FLOP accounting
(`INFINITE-CONTEXT.md:53-55`, `PYRAMID-IVF.md` via `NEXT-MODEL-ARCH-v2.md:29`:
NumPy IVF p=64 1.518 s vs exact GEMM 0.240 s — **MEASURED**).

Reference point `B0` (arithmetic from MEASURED shapes: 12 layers, d=768,
d_ffn=3072, two SwiGLUs per block per `ROUTER-INERT.md:46-54`): one average
block-pass ≈ 33.2 MFLOP/token at training window W=2048 (FFN 28.3 + attention
projections 2.8 + GQA scores/AV 6.3 on GQA blocks, averaged over the
kda,kda,gqa tiling), so one full forward ≈ 398 MFLOP/token ≈ `2·N` check
(382.7 MFLOP at N=191.35M). **Arithmetic, not a wall measurement.**

**DECISION — accounting identity.** Per token, charged cost is

```
C_t = C_loop + C_sparse + C_tape + C_store + C_jepa + C_patch_saved(negative)
B   = mean_t C_t        (budget is a mean over the sequence/batch)
B_cap = hard per-token ceiling (§5); routers propose, the cap disposes.
```

**DECISION — routing architecture.** One shared trunk, one small head per
subsystem. Trunk input = `[h_t (d), s_t (4 scalars)]` where `s_t` =
log-position/length scalars and `log‖h_t‖` (no position embedding table —
see failure mode F4, §4); trunk = `Linear(d+4 → 128)`, output `z_t`.
A budget embedding table (16 buckets × 128, indexed by the conditioned
budget bucket of §2) is added to `z_t`. Each head is a single
`Linear(128 → k_s)`. Router FLOPs/token ≈ 0.20 MFLOP at d=768
(arithmetic) — 0.05% of `B0`. Routers read detached copies of `h` where the
subsystem is detached by design (store keys, sparse block scores), matching
the existing causality rules.

### Subsystems competing for B

| # | Subsystem | Router inputs (beyond trunk) | Decision form | Cost formula (per token unless noted) | Router params added |
|---|---|---|---|---|---|
| S1 | **Loop passes** (MoR-style) | pass index `p`, residual norm `‖h_p−h_{p−1}‖` (feeds trunk scalar), loop-window flag | **Exit threshold**: hazard `p_exit(p)=σ(head(z))`; exit at first `p` with `p_exit > τ(B)`, forced exit at trained `P_max` | `(passes−1) · L_loop · C_block`; at 191M, L_loop=6 blocks [3:9], ≈ **199 MFLOP per extra pass** (arithmetic, W=2048) | 129 |
| S2 | **Sparse attention blocks** (MoBA-style over IVF block index) | per-GQA-layer block scores `q·meanpool(k_block)` (amortised per 64-token block), layer embedding | **Top-k blocks**: `k` chosen by thresholding scores at a `B`-dependent quantile; k∈{0,8,32,128} | `layers_GQA · m · 64 · 2·d` MACs ≈ **25.2 MFLOP/token at m=32, 100.7 at m=128** (4 GQA layers, arithmetic). Window W is base cost, not charged to S2 | 129/layer ×4 = 516 (+512 layer emb) |
| S3 | **Tape read/write** (content-addressed shared bank, v2 D6) | cells-written count, max read cosine (trunk scalar) | **Gate sigmoid ×2**: write if `σ>τ_w(B)`; read-strength α scaled by `σ_r(B)` | write 0.098 MFLOP (`768×64` proj) + read `cells·64` MAC ≈ 0.26 MFLOP at 2048 cells (arithmetic) | 258 |
| S4 | **IVF episodic store read** | block-boundary pooled hidden (64 tok), novelty = 1 − max cos to recent keys | **3-level probe gate**: p ∈ {0, 16, 64} by threshold on predicted utility | rescore ≈ `p·(nchunks/1024)·128` MAC per selection round ÷64 tok ≈ **0.25 MFLOP/token at T=4M, p=64** (arithmetic; **wall UNKNOWN**, measured slower than exact scan — see §0) | 387 (3-way) |
| S5 | **JEPA draft refinement** (faithful 4-role form only) | draft residual `‖ẑ_m − ẑ_{m−1}‖` between refinement passes, step-boundary flag | **Exit threshold**: drafts `M_t ∈ {1..4}`, stop when residual change `< ε(B)` | per draft ≈ 1 block-pass over K=2 slots + latent predictor (98k MAC, `NEXT-MODEL-ARCH-v2.md:263-269` MEASURED shapes), charged **per step-token**: at an ASSUMED 256-token step, ≈0.13 MFLOP/text-token/draft (arithmetic; exact charge **UNKNOWN** until faithful JEPA is wired — it currently refuses loops/stores, v2 §6) | 129 |
| S6 | **Multimodal patch tokens** | patch-encoder features, 2×2-neighbourhood similarity (merge redundancy), per-image budget | **Keep/merge top-k clusters**: keep fraction `f(B)` of patches; dropped patches merge into kept neighbours | **saving** of `(1−f)·1024` tokens/image × `B0`/token forward (encoder cost is sunk). At 1024 tok/img primary (`NEXT-MODEL-ARCH-v2.md:33`, MEASURED encoder 1,989,376 params) | 129 |

**Key honesty point (DECISION, from the arithmetic above):** S3/S4/S5 are
~1000× cheaper in FLOP-equivalents than one loop pass. A pure λ·cost price
will therefore never starve or fund them on cost grounds — λ effectively
trades S1 against S2 only. Cheap subsystems get **per-subsystem usage bands**
(min/max mean-usage, enforced by the balance term in §2 and the priority
order in §5), not just a price. Their real scarce resource is wall-clock
(gathers, IVF probes), which FLOP-eq understates — stated, not hidden.

**S2 gate (MEASURED failure, binding).** On the current checkpoint, block
mass capture failed in all 4 GQA layers: best non-oracle mass at ≤10% scan
is 0.325 (layer 2, tiled) to 0.940 (layer 11, global), and even the oracle
fails layers 2/5/8 at every m (`GQA-SHARP.md:12-18,170-183`). Layers 2/5/8
are diffuse over long pasts (dilution, not a selector problem); layer 11 is
sharp but mean-pooled scoring misses single-token spikes. **DECISION:**
S2 ships **OFF** (m=0, window-only fallback: exact 8192-token window +
KDA gist, the scoped claim of `INFINITE-CONTEXT.md:35-41`). It may be
enabled only after the same sharpness protocol (`GQA-SHARP.md` arm B:
extract real GQA q/k/v, mass/relerr at ≤10% scan, per-layer no averaging)
passes on the **new** model's checkpoint. If it fails again, S2 stays
window-only permanently — the budget it would have spent goes to S1.

---

## 2. Training objective

**DECISION — loss.**

```
L = L_task                              (CE; per-pass CE while S1 is claimed, see below)
  + λ · mean_t C_t / B0                 (priced cost, dimensionless)
  + Σ_s β_s · L_bal,s                   (aggregate-entropy load balancing)
```

- **λ is EXTERNAL and fixed per batch — never a parameter.** Past lesson,
  MEASURED: when the model could learn its own auxiliary weight it drove
  `loop_loss_weight` 0.5→0.05 (the floor) and lost +0.028 BPB
  (`SELFHPARAMS-REFUTED.md:21,26-29`). A learned λ is the same failure with a
  different name: the model zeroes its own price and always-max spends.
  λ is set by the training config/sampler (§2, budget conditioning) and
  journalled; the config parser round-trip gate (P2, `NEXT-MODEL-GATES.md:44`)
  must prove the sampled λ is the λ applied.
- **Load-balancing form (DECISION):** aggregate entropy, not per-token.
  For subsystem `s` with discrete choices (pass count, probe level, block
  count, draft count), `p̄_s` = batch-mean usage distribution and
  `L_bal,s = −H(p̄_s) = Σ_j p̄_j log p̄_j`. This penalises aggregate collapse
  (one choice takes everything) while leaving per-token decisions free to be
  confident. For sigmoid gates (S3), target-rate form:
  `L_bal = (mean σ − r(B))²` with `r(B)` the budget-implied target rate.
  β_s starts at 0.01 (DECISION, sweep {0, 0.003, 0.01, 0.03}); the existing
  MoR BCE balance (`tests/test_adaptive.py:162-171`) is the candidate reuse,
  its quality **UNKNOWN**.
- **Per-pass loss:** while any depth claim is made for S1,
  `loop_loss_weight > 0` and counter `pass_loss > 0` are launch requirements
  (P5, `NEXT-MODEL-GATES.md:47`; W4 below). Training uses the differentiable
  surrogate (ACT-style soft alive weights `w_t`, `Σw_t=1`, as in the proto
  design cited above); eval uses deterministic threshold exit. The
  train/eval mismatch is a named risk (§4, F5).

**DECISION — λ curriculum (high → target).** λ(t) starts at 4×λ_target for
the first 20% of steps, cosines to λ_target by 50%, then constant.
Rationale: early per-pass CE gaps are large (the proto header notes gaps
≫0.02 nats early, <0.02 late — design note, **not** a result), so a merely
target λ is invisible early and routers lock into always-max before trunk
features form; a high initial price makes the cost term decisive while
features are still generic. The symmetric danger — high λ starving a
subsystem before it becomes useful (absorbing state, §4 F3) — is guarded by
β_s at its maximum during the curriculum phase and per-subsystem minimum
usage floors (§1) that decay to zero by 50% of training. Both guards are
DECISION; if the proto verdict shows collapse under this schedule, the
schedule flips before any super-adaptive run (owner decision, §6).

**DECISION — budget-conditioned training (elastic serving).** One checkpoint
serves many budgets: λ is sampled **per batch** (whole-batch locked — static
graphs and KDA chunking require one decision regime per batch; cf. the
elastic proto's sampling design, `ELASTIC-LOOP.md:35-38`) log-uniformly,

```
λ ~ LogUniform(λ_target/4, λ_target·4),   γ-mapping: implied B ≈ B0·(λ_target/λ)^γ, γ=1 DECISION
```

and `log(λ/λ_target)` bucketed into the 16-entry budget embedding the
routers condition on. λ_target itself **UNKNOWN** — set from the proto
verdict sweep (proto design sweeps per-pass prices {0.01, 0.02, 0.03} in
units of nats/pass; super-adaptive λ is in nats per unit relative cost, so
the numbers are not interchangeable — convert via §1 costs). Sampling range
must include λ values whose implied B hits both the low-budget region
(≤0.85·B0, where dominance must be won, §3) and the hard cap.

---

## 3. Frontier measurement protocol

**DECISION — arms.** (a) **FIXED**: every subsystem at a fixed setting on a
grid (passes∈{1,2,3}, m∈{0} while S2 is gated off, tape on/off, probes
∈{0,16}, drafts∈{1,2}). (b) **ADAPTIVE**: one checkpoint, conditioned λ
grid. Same backbone, tokens, data order per seed.

**DECISION — curve, not point.** For each arm, plot quality vs **measured**
mean cost (MFLOP-eq/token from counters, never nominal settings):

- x: mean cost/token (counter-derived), with tok/s as secondary axis.
- y1: held-out BPB (live and average weights both, reload-scored per C1;
  denominator provenance per `NEXT-MODEL-GATES.md:167-176` — manifest,
  tokenizer sha, bytes/token stated with every number).
- y2: agent cells (existing 3-cell csv/json/sort pass@1 harness shape,
  `NEXT-MODEL-ARCH-v2.md:34` — MEASURED best 3/3 on fix3 ckpt).
- y3: synthetic depth (seen depths d2/d3 and unseen d6/d8 chained arithmetic).
  **MEASURED warning:** all loop forms to date fail depth generalisation at
  proto scale (best d6 = .047, `NEXT-MODEL-ARCH-v2.md:25`); y3 is a diagnostic
  slice, not a gate, until some form passes d6/d8.

Budget points (DECISION): implied B/B0 ∈ {0.85, 1.0, 1.15, 1.3, 1.6, 2.0},
comparing arms at **matched measured mean cost** by interpolation, 3 seeds,
95% CI over seed deltas (the G4 rule, `NEXT-MODEL-GATES.md:101-107`).

**DECISION — dominance criterion (pre-registered).** ADAPTIVE dominates iff
at every matched-cost point its BPB is ≥ FIXED within noise (CI excludes
−0.005 BPB) **and** it is strictly better at ≥1 low-budget point (≤1.0·B0)
by ≥0.010 BPB (the existing `bpb_gate` MAX_DELTA, `NEXT-MODEL-GATES.md:52`).
Matching only at high budget, or losing at low budget, is a **FAIL** — that
is fixed allocation with extra parameters. Equal zeros on any metric =
inconclusive, never a benefit (`NEXT-MODEL-GATES.md:108-109`).

---

## 4. Failure modes from our own history, and the watchdog that catches each

Watchdogs W1–W6 are from `NEXT-MODEL-GATES.md:81-86` (MEASURED text). Where
W1–W6 as written do not quite reach a failure, the row says so and names the
extension as DECISION — a lesson in prose does not exist (that file:32-33).

| # | Failure | Own-history precedent | Watchdog |
|---|---|---|---|
| F1 | **Router collapse to cheapest** (mean passes→1; JEPA/tape gates→0) | Learned `loop_loss_weight`→floor, +0.028 BPB (`SELFHPARAMS-REFUTED.md:21-29`, MEASURED) | **W4** (pass-curve flatness: total pass1→passP gain <0.001 BPB while depth claimed = alarm; distance exactly 0 = abort) + **W6** counter-delta abort. Extension (DECISION): journal per-subsystem mean usage every eval; mean passes pinned at 1.0 for 2 evals while budget conditioned above minimum = alarm |
| F2 | **Router ignores budget** (always max; realised B ≫ conditioned B) | ω rows untrained at test re-applied full updates — spend without training (`NEXT-MODEL-ARCH-v2.md:26`, MEASURED) | **W6** extended (DECISION): realised-vs-conditioned mean cost deviation >20% at 2 consecutive evals = alarm, claim frozen. W1–W6 as written do not catch this; it needs the new journal row |
| F3 | **Subsystem starvation** (tape/store/JEPA usage→0 while others spend) | Tape decorative class: zero read identical outputs (`NEXT-MODEL-GATES.md:85`, MEASURED); JEPA counters firing with zero supervision mass (lines 26, 46) | **W5** (tape read share == 0 = alarm), **W3** (JEPA `last_latent_std ≤0.05` / cos >0.99 / anti-collapse share >0.50, 2 probes = alarm), **W6** (any P4 counter delta 0 with inputs present = abort). Store: `keystore_read`/`keystore_ivf_probes` rows of the P4 table (lines 66–67) |
| F4 | **Length/position overfit in routers** (spend keyed to position, not content) | JEPA readout length overfit: gold-chain readout d6 0.042/0.127 (`NEXT-MODEL-ARCH-v2.md:27`, MEASURED); tape extrapolation 0/200 at 64/128 both forms (line 28) | **W7** (held-out rises while train falls) + **W2** (base gate abort). Extension (DECISION): usage-vs-position-bucket slice journalled every eval; a router whose spend is monotone in position bucket while content features are flat = alarm. Trunk takes position only as log scalars (§1) to limit the surface |
| F5 | Soft-surrogate routers that never fire discretely (train/eval mismatch; router grad→0) | One-expert router grad exactly 0, output bit-identical under 500× randomisation (`ROUTER-INERT.md:25-26`, MEASURED) | §4 router row gates (`NEXT-MODEL-GATES.md:118`): randomise router weights 500× — output must change; router grad norm >0 is the evidence. Plus **W6**/§4-G3 ablation (zero the subsystem: output must move) |
| F6 | Live-vs-average divergence hiding router decay | `cont_v2`: live 47.70 BPB vs average 1.1745 (`NEXT-MODEL-GATES.md:24,81`, MEASURED) | **W1** as written (alarm >0.05 BPB divergence; abort >0.20). Reload-scored promotion (C1, lines 93–94) — never journal numbers |

---

## 5. Param/FLOP budget table

Router params are **arithmetic** from the §1 shapes (trunk `(d+4)·128+128`,
budget emb 16×128, layer emb 512–768, heads as tabled in §1).

| | 191M base (MEASURED shape) | 350M (ASSUMED — `SCALING-LADDER.md` absent) |
|---|---|---|
| Base params | 199,508,740 P4-default total (`NEXT-MODEL-ARCH-v2.md:50`, MEASURED count) | 350,000,000 ASSUMED |
| Assumed shape | d=768, 12L, 4 GQA layers | d=1024, 16L, 6 GQA layers (ASSUMED rollup; replace when ladder lands) |
| Trunk | 98,944 | 131,712 |
| Budget emb + layer emb | 2,048 + 512 | 2,048 + 768 |
| Subsystem heads (S1–S6) | 1,548 | 1,806 |
| **Router total added** | **103,052 (0.052% of base)** | **136,334 (0.039% of base)** |
| Router FLOPs/token | 0.20 MFLOP (0.05% of B0) | 0.26 MFLOP (0.04% of 2N≈700) |
| B0 (1 pass, W=2048 accounting) | ≈398 MFLOP/token | ≈700 MFLOP/token (2N arithmetic, excl. scores) |
| Worst-case extras at all-max | S1: +398 (2 extra passes to trained P=3) · S2: +101 (m=128) · S3+S4+S5: ≤1 MFLOP-eq · S6: ≤0 (saving) | scale-free: extras ≤1.26·B0 by same fractional caps |

Existing subsystem params are **not** router-added and not re-counted here:
tape projections 1,772,544, KeyStore 197,378, faithful JEPA 106,753, patch
encoder 1,989,376 (all MEASURED counts, `NEXT-MODEL-ARCH-v2.md:41-48,261-269`).

**Hard-cap rule (DECISION, binding).** Per-token realised cost is truncated
to `B_cap` **after** routers propose, in priority order: (1) base forward,
(2) tape write/read, (3) store probes ≤16, (4) loop passes in ascending
order, (5) JEPA drafts, (6) sparse blocks in descending score. Set
`B_cap = B0 + loop_max + sparse_max + cheap_max ≈ 898 MFLOP/token at 191M
(≈2.26×B0)`; at inference window 8192 the base grows (GQA score cost
25.2 MFLOP/layer/token, arithmetic) and `B_cap` is recomputed from the same
formula, never copied. Worst case is therefore bounded by construction even
if every router saturates — the cap is deterministic code, not a learned
behaviour. Mean-budget overhead of the routers themselves stays ≤0.06% at
every conditioned B above the minimum (arithmetic).

---

## 6. Build order

Dependency-first; each step's decisive test exists in prior reports.

1. **S1 loop passes first.** Proto exists (`tools/adaptive_loop_proto.py`,
   design only, verdict PENDING); MoR/MoD code + router-grad tests exist
   (`tests/test_adaptive.py`). Decisive test: the proto verdict
   (`research/ADAPTIVE-LOOP.md` when it lands) under §3's dominance rule at
   proto scale, then isoFLOP BPB at 40M/0.5B tokens
   (`FRONTIER-IDEAS.md:312-313` — MoR's own cheapest test).
   **If the proto verdict is FAIL, S1 does not enter the super-adaptive
   design; the remaining subsystems are re-priced without it.**
2. **S3 tape gating second** — only after the pending in-model test
   (content vs shift vs off at equal tokens; blocker table,
   `NEXT-MODEL-ARCH-v2.md:188`). Decisive: held-out BPB moves **and**
   zero-read ablation moves output (zero-read already MEASURED load-bearing
   on copy proto, line 28; reverse barely uses read — both facts bound the
   claim).
3. **S4 IVF store third** — only after the GPU-wall measurement
   (**UNKNOWN**, `NEXT-MODEL-ARCH-v2.md:192`). Decisive: IVF wall beats
   exact scan at production p on real keys at P3 scale, plus in-model BPB.
   FLOP-eq pricing is meaningless for S4 until wall is measured.
4. **S5 JEPA drafts fourth** — only after the faithful-JEPA v2 gate
   (PENDING, `NEXT-MODEL-ARCH-v2.md:187`; bolt-on form is CLOSED, line 27).
   Decisive: v2 gate at its pre-stated depth threshold with W3 probes green.
   Until then S5 has no substrate to allocate to.
5. **S2 sparse attention last, gated.** Decisive: `GQA-SHARP.md` arm-B
   protocol re-run on the new checkpoint, ≥3/4 layers passing
   (mass ≥0.99, relerr ≤0.01, scan ≤10%). Fallback = window-only (§1),
   permanently if it fails again.
6. **S6 patch pruning in parallel, as a separate arm** — vision is a
   separate run shape today (refuses `pack_docs>1`/keystore, v2 D11), so it
   cannot join the text P4 base; decisive test is image-text eval at matched
   tokens/image on the multimodal smoke (font-sweep legibility,
   `research/NATIVE-MULTIMODAL.md` §4.4).

**Top risk.** Collapse-to-cheapest before utility forms (F1/F3): priced,
soft-surrogate routers can starve a subsystem in the first curriculum phase,
it then receives no gradient and never becomes useful — the absorbing state
our own history keeps producing (learned weights to floor, inert routers,
zero-read tape). λ and β guards are DECISION, unproven; the §3 dominance
criterion at low budget is the only honest arbiter, and it is exactly where
collapse shows up first.

## Explicitly not claimed

- Adaptivity works. No super-adaptive measurement exists.
- The proto's λ sweep transfers: its verdict file does not exist yet.
- S2 will pass on the new checkpoint: current evidence is 0/4 layers.
- 350M shape: ASSUMED placeholder until `research/SCALING-LADDER.md` lands;
  §5's 191M column and all cap formulas are shape-independent by design.

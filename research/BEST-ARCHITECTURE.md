# BEST-ARCHITECTURE — one target model for the 16GB single-card program (RTX 5070 Ti)

**Status: DESIGN spec, read-only composition. No code changed, no run launched.**
**Date:** 2026-12-16. **Sources are law:** local measured verdicts first, primaries second.
Every number carries a tag: **MEASURED** (local, file:line or journal named),
**MEASURED(brief)** (supplied by manager, not relocated locally in this audit),
**PAPER** (primary claim, not reproduced here), **DESIGN** (proposed here, unmeasured).
Where brief and local file disagree, both are printed and the disagreement is a prep item, not a choice.

Primaries in one line each (PAPER, via LOOP-PRELUDE-TRAINING-SPEC §0):
Inkling 2 Mini — 24 layers, prelude+middle-loop x3+coda, AttnRes, gated message
(init gain 0), NVFP4 experts + MXFP8 last-4, prune 384->128 experts + heal,
variable-loop to 10 passes. GLM-5.4 — prelude 26 / loop 28 x2 / coda 24 (PAPER-2°),
gated progressive updates, continued training from pretrained GLM-5, loop-from-scratch
admitted to lag at matched compute. Kimi AttnRes — softmax depth mix replaces unit-weight
PreNorm accumulation (48B/1.4T tokens, PAPER). Parallel leaderboard (PAPER, brief):
search lift is the lever (Inkling +61.5 biggest); knowledge-in-weights is weak.

---

## 1. Target architecture v1 — two variants, one backbone

### 1.1 Shared backbone (the shipped 650M smoke lineage, MEASURED)

`wt-v3/configs/train600m_smoke.toml:12-37` is the proven shape. Both variants keep it
byte-identical except the loop fields marked †.

| field | value | tag |
|---|---|---|
| total params | 649,638,543 (meta-count) | MEASURED `train600m_smoke.toml:8-9` |
| layers / d_model / n_heads / n_kv_heads / head_dim | 15 / 1280 / 20 / 2 / 64 | MEASURED `:13-17` |
| d_ffn (dense FFN width) | 5120 | MEASURED `:18` |
| vocab | 32773 (= 32768 + 5 added-token ids 32768..32772 carried on disk) | MEASURED `:10-11,19` |
| seq_len / pack_docs / batch | 2048 / 4 / 1 | MEASURED `:20,47-48` |
| attn_pattern | kda,kda,gqa x5 -> 10 KDA : 5 GQA | MEASURED `:21` |
| KDA:GQA ratio | **2:1** (10:5) | MEASURED (arithmetic on `:21`) |
| c_lat / kda_chunk | 64 / 64 | MEASURED `:22-23` |
| weight_qat / lowbit_mode | ternary_native / nvfp4 (NVFP4 read path; MXFP8 last-4 is Inkling PAPER, **not in our engine** — DESIGN defer) | MEASURED `:24-25`; PAPER for MXFP8 |
| hi_precision_blocks | 1 (block 0 at 4-bit; rest ternary) | MEASURED `:26` |
| factor_bits / embed_rank / ffn_tsct_rank | 2 / 128 / 0 | MEASURED `:27-29` |
| moe_experts / moe_topk / moe_shared / moe_dispatch | 1 / 1 / 1 / capacity (**dense-equivalent; no routed experts in V1**) | MEASURED `:30-33` |
| expert_ffn width | n/a in V1 (dense d_ffn 5120 serves every token). A future MoE pilot uses expert_ffn << 5120 with E>=128,k>=2 (staged pilot, RESEARCH50-staged-moe §4) — DESIGN, not V1 | DESIGN |
| activation_store | bf16 | MEASURED `:37` |
| grad_checkpoint | true | MEASURED `:63` |
| shadow_dtype / optimizer | bf16 / adamw8bit (shipped; Muon routing is code-present, not production — §2) | MEASURED `:65-66` |
| weight_average (EMA) | 0.995 | MEASURED `:61` |
| lr / warmup / schedule / min_lr_ratio / seed | 5e-6 / 0.02 / wsd / 0.1 / 7 (smoke values; Phase-1 LR is a DESIGN decision in §3, not inherited silently) | MEASURED `:49-53` |

### 1.2 V1-plain (proven smoke lineage)

`loop_passes=1`, `loop_start_frac=0.0`, `loop_end_frac=1.0` (MEASURED `:34-36`).
The shipped loop is OFF: P=1 builds no gates (LOOP-PRELUDE §a.1). Applications/token = 15.

### 1.3 V1-loop (spec §a.2 partition, DESIGN until Phase 0 passes)

Same 15 stored layers, repartitioned — no new backbone params except AttnRes/gate (~5.2M, DESIGN §a.3):

| segment | layers | runs | AttnRes block |
|---|---|---|---|
| prelude | 0-3 (4L) | once | B1 |
| loop (weight-shared) | 4-11 (8L) | P times | B2 (4-7), B3 (8-11) |
| coda | 12-14 (3L) | once | B4 |
| embedding | — | — | B0 `v0=RMSNorm(e_x)` |

† Config delta vs V1-plain: `loop_start_frac=4/15≈0.267`, `loop_end_frac=12/15=0.8`,
`loop_passes=P in {2,3}`, `loop_scan=false` **mandatory** (the two mechanisms sharing the
`loop_passes` knob must not be conflated, LOOP-PRELUDE §a.1 — DESIGN rule),
`attnres=true` (new knob, DESIGN §a.3.4), `loop_pass_ce_weights=[0.5]*(P-1)+[1.0]` (DESIGN §c).
Applications/token: P1=15 (1.00x), P2=23 (1.533x), P3=31 (2.067x) (DESIGN arithmetic on partition).
Per-pass semantics (DESIGN): KDA state **resets every pass** (`scan_carry` counter must read 0);
GQA recomputes per pass in training; every pass starts from prelude output `v1`;
passes >=2 also read previous-pass message through the gated channel
(`kappa=1-tanh(Fz)`, `gamma=tanh(Gz)`, `F,G` zero-init so gamma=0 exactly at init — PAPER formula,
Goodfire appendix). FERN anchor overlay is Arm D only (§3), never bundled silently.

### 1.4 Cost table per variant (DESIGN arithmetic from measured rates, labelled)

Rates: 650M eager 8,195 tok/s, graph 9,270 tok/s, peak ~10 GiB — MEASURED(brief).
⚠️ Disagreement to resolve before launch: the shipped config has `cuda_graph=false`
(capture segfaulted 2026-12-16 at HEAD cd1ece8, `train600m_smoke.toml:4-7`), so the
graph rate is **not** the shipped-config rate until capture is re-proven (prep item §3.1).
Loop rates assume tok/s scales inversely with applications (embed/head fixed costs make
this slightly conservative, stated not hidden — LOOP-PRELUDE §e).

| variant | eff. tok/s eager / graph | peak GiB | static B/p | peak B/p | 500M tok | 2B tok |
|---|---|---|---|---|---|---|
| V1-plain P1 | 8,195 / 9,270 MEASURED(brief) | ~10 MEASURED(brief) | 8.01 adopted Tier-2 MEASURED(brief); 4.85 GiB DESIGN arithmetic | 16.5 (10 GiB / 649.6M, DESIGN arithmetic) | 16.9h / 15.0h DESIGN | 67.8h (2.8d) / 59.9h (2.5d) DESIGN |
| V1-loop P2 (x23/15) | ~5,345 / ~6,046 DESIGN | ~10 + AttnRes tensors ~21MB DESIGN (§a.4) | 8.01 + ~0.08 (5.2M gate params) DESIGN | ~16.6 DESIGN | 26.0h / 23.0h DESIGN | 103.9h (4.3d) / 91.9h (3.8d) DESIGN |
| V1-loop P3 (x31/15) | ~3,965 / ~4,485 DESIGN | same DESIGN | same DESIGN | ~16.6 DESIGN | 35.0h / 31.0h DESIGN | 140.1h (5.8d) / 123.9h (5.2d) DESIGN |
| 191M reference (graph+FLA) | 28,141 @8192 MEASURED(brief) | ~10GiB-class at 650M only; 191M peak not stated here | — | — | 4.9h DESIGN | 19.7h DESIGN |

Wall-clock consequence, stated plainly: at 2B tokens the loop variants cost **+54% (P2) to
+107% (P3)** wall vs plain at equal tokens. IsoFLOP is the honest comparison (§3 Phase 0):
the loop must repay that multiplier in held-out BPB or it does not ship.

---

## 2. Component adoption table

Status vocabulary: **ADOPTED-MEASURED** / **PENDING-PROBE** (named experiment + gate) /
**REJECTED-MEASURED** (killing numbers listed; no resurrection without a new mechanism,
standing rule). Every adopted/pending component names the journal counter that must fire
(flag on => counter grew, else the run is void — the KDA 0-backward lesson) and its kill trigger.

| component | status | evidence | counter that must fire | kill / rollback trigger |
|---|---|---|---|---|
| KDA:GQA 2:1 hybrid, ternary_native + NVFP4 read, hi-precision block0 4-bit | ADOPTED-MEASURED | shipped smoke lineage, 650M fits and runs (`train600m_smoke.toml:21-26`; rate/peak MEASURED(brief) §1.4) | per-kind forward counts (kda/gqa) = layers x steps; ternary read count > 0 | any kind counter = 0; step time > 2x smoke rate on launch card (§3.1 timing drill) |
| Fused AdamW8bit (bf16 shadow) + int8 grads SR | ADOPTED-MEASURED | shipped optimizer (`:65-66`); int8-grads SR no-EF passes Protocol A (+0.000002 @200, RESEARCH50-optimizer-memory §0) | optimizer step count = steps; grad finite count | loss divergence vs fp32-AdamW reference arm in gate harness |
| int8 EMA + int8 error-feedback (Tier-2 adopted stack, 8.01 B/p static) | ADOPTED-MEASURED(brief) | brief verdict: int8-EF + int8-EMA adopted at 8.01 B/param; GaLore FAIL and ternary-master FAIL below are its rejected alternatives | EMA update count = steps; EF residue applied count > 0 | EMA counter = 0 (silent no-EMA run); static bytes re-measured from state dicts != 8.01 B/p claim |
| Muon routing (2D hidden -> Muon, embed/head/scalars -> AdamW) | PENDING-PROBE — not production | code-present (`optim/muon.py` route, STABLE-SCALE §8) but per-param Python loop, ~100s launches, not graph-capturable (ENGINE-PRO §40) | muon step count; polar-decomposition call count | probe = isoFLOP A/B at calibrated LR (LR-MUON recalibration is a precondition — uncalibrated Muon updates were 12-48x too small, REVOLUTION); kill if step time kills graph path or BPB not <= AdamW8bit at equal wall |
| Fused AdamW / fused CE kernels | PENDING-PROBE | named in stack audits as not-yet-production (ENGINE-PRO/V3-CPP-AUDIT); no local tok/s verdict relocated in this audit | kernel launch count in journal; tok/s drill (§3.1) | kill if 200-step timing drill shows < 1.10x vs eager baseline (complexity unjustified) |
| Loop-prelude partition (P2/P3 weight-shared middle loop) | PENDING-PROBE — Phase 0 arms B/C (§3) | Inkling/GLM PAPER positive; local loop line FAILED repeatedly (§2 below) | `loop_fwd` = steps x (P-1) exactly; per-pass CE counters each > 0; `scan_carry` = 0 | G-pay fail (B and C both > A-0.02 BPB at isoFLOP) => loop line closes, ship V1-plain. G-flat fail also kills (no rescue by retune) |
| AttnRes (Block AttnRes depth mix over block sums) | PENDING-PROBE — Phase 0, optional arm A' isolates it | Kimi PAPER (48B/1.4T); unmeasured at our scale (LOOP-PRELUDE §f.3) | `attnres_msg` applications = expected count; mixer oracle PASS (<1e-5, §d verifier) | A' (AttnRes, no loop) worse than A by >0.02 BPB => AttnRes hurts here, loop arm results confounded negative; drop AttnRes from any redesign |
| Gated message (gamma=0 init, learned) | PENDING-PROBE — bundled with loop arms | PAPER init-identity (loop model IS the non-loop twin at init); our forced-beta loop shocked from step 0 (LOOP-PRELUDE §b) | `mean\|gamma\|` telemetry per site; G-gate: mean\|gamma\| > 0.01 at end | gamma still ~0 at end => gate never learned, line closes per kill rule (no LR retune under this spec) |
| FERN zero-homogeneous anchor (on message/prelude mixing) | PENDING-PROBE — Arm D only, bundled test | MEASURED proto: bits R3 2.8554 vs 4.5664, RMS32/3 1.001 vs 1.128, div@32 0.816 vs 0.186 — but G1 flatness FAIL +0.0283 (FERN-LOOP-SPEC §7) | `anchor_applied` count = passes x steps | adopt iff BPB(D) <= BPB(C)-0.005; within ±0.005 drop it. Standalone anchor as flatness cure is REJECTED-MEASURED (see below) |
| Dual-bank KV (`-ln2` overlap, O(L+W)) | PENDING-PROBE — Arm E, NOT_RUN until KV interface + step-0 verifier exist | PAPER FERN/GLM analogue; local Arm C NOT_RUN (no KV-cache interface, FERN-LOOP-SPEC §7). Serving-memory only, zero training benefit (LOOP-PRELUDE §c2.2) | Bank2-write count; step-0 equivalence maxabs < 1e-5 pre-training | equivalence verifier fails => arm void, do not build on it. Not in V1 training path regardless |
| MoE prune+heal à la Inkling (384->128 experts, heal by distillation) | REJECTED for V1 (scale argument, §3.4) / PENDING-PROBE only inside a future MoE pilot | PAPER at Inkling scale (26B-class, 1T-token heal); at 650M dense our expert count is 1 — there is nothing to prune | (pilot only) prune-step counter; heal-token count; pre/post-prune BPB delta | skip at V1: heal cost exceeds plausible gain at 650M (§3.4). Revisit only if a MoE variant is adopted by its own pilot gate |
| Staged MoE (A dense -> B cluster shards -> C router+core) | PENDING-PROBE — isoFLOP pilot (RESEARCH50-staged-moe §4) | feasibility MEASURED (3B staged <=~8.5 GiB/stage, monolith 23.05 GiB blocked); quality UNKNOWN, pilot decides | per-stage step counts; frozen-param grad count = 0 in B/C | pilot staged > monolithic by >0.02 BPB at isoFLOP => staged quality claim dead; staging remains a VRAM tool only |
| Trained indexer / MSA2-style sparse selection | REJECTED-MEASURED (line closed) | LSA CLOSE, mass 0.838 (brief); plug-in selectors 0/4 layers, oracle fails 3/4 (GQA-SHARP via INFINITE-CONTEXT §1); HCA/CSA zero-shot relerr 0.69-0.92 | — (closed) | no resurrection without a new mechanism. The 2:1 KDA:GQA hybrid with exact 2048 window is the shipped answer |
| Search-SFT data (oracle + compositional + repo-scale tool trajectories) | PENDING-PROBE — Phase 2 (§3) | PAPER: search lift is the lever (Parallel, Inkling +61.5); local RLVR Phase-A pattern (rejection-sampled oracle SFT) is the proven local form (RESEARCH50-rlvr-recipe §2) | accepted-trajectory count; oracle-token fraction >= 15% of supervised tokens | own-oracle license gate fails (no clean oracle for a family) => that family excluded, not approximated. Pass@k gate (§4) blocks RL until re-measured |
| RL (GRPO/RLVR) | REJECTED-MEASURED today / PENDING-PROBE only after Phase-A gate | pass@1 34% brief / 6% local pre-fix3, pass@8-pass@1 gap = 0 => zero advantage from dead groups (RESEARCH50-rlvr-recipe §0-1 MEASURED) | mixed-success group fraction; advantage-nonzero group count | refused until pass@8-pass@1 >= 10pts AND train pass@1 >= 20% (RL-1 gate, verbatim). Then a 200-step pilot decides keep/kill |

### 2.1 Rejected lines (killing numbers; no resurrection without a new mechanism)

| line | killing numbers | tag |
|---|---|---|
| GaLore (r32) | Delta@200 +0.237 (K50) / +0.163 (K10) vs gate <= +0.02 | MEASURED RESEARCH50-optimizer-memory §1 |
| Ternary master (codes-only / SR flips) | code agreement 76.7% @800 vs >=99% gate; deterministic-flip redesign measured 98.71% (brief) — still FAIL | MEASURED §1-3; MEASURED(brief) 98.71% |
| int8 master (ref) | agreement 86.0% @800, rel err 0.263 vs bf16 ref 0.061 | MEASURED §1 |
| Priced exits / adaptive loop / MoR router | router exit@1 = 100% at 300 steps; learned `loop_loss_weight` driven 0.5->0.05 floor; oracle-match 0% | MEASURED ADAPTIVE-LOOP via RESEARCH50-mor-revival |
| LOOP-H proto (production loop form) | G1 FAIL bits(R32)-bits(R3) = +0.0358 > 0.02, 4500 steps | MEASURED RESEARCH50-loops-scale |
| FERN anchor as flatness cure (standalone) | G1 FAIL +0.0283 (R3->R8 step), despite RMS/divergence conjuncts passing | MEASURED FERN-LOOP-SPEC §7 |
| DEQ infinite loop | D1 P8 d2 .048 vs DEEP8 .816 (-76.8pts); DEEPWIDE wins by ~43pts | MEASURED EXPERIMENTAL-TECH-SPECS §2 |
| JEPA (all variants) | text BPB +17.9% vs LM; synth d6 .026 = chance; faithful v4 pred .076 vs .30 bar | MEASURED EXPERIMENTAL-TECH-SPECS §3 |
| SGF field tier | REAL-FIELD-DEAD (brief); field-only = the plug-in compression path already failed (relerr 0.69-0.92) | MEASURED(brief); MEASURED SGF-LONGCTX-SPEC §0 |
| LSA line | CLOSE, mass 0.838 (brief); block selection 0/4 layers non-oracle | MEASURED(brief); MEASURED GQA-SHARP |
| MTP parallel heads | M2/M4 BPB 1.758/1.979 vs control 1.362; acceptance@2 10.84% vs 40% bar | MEASURED EXPERIMENTAL-TECH-SPECS §6 |
| CSA/HCA zero-shot plug-in | relerr 0.69-0.92 tiled vs <=0.05 gate; best hybrid 0.230 | MEASURED EXPERIMENTAL-TECH-SPECS §7 |
| Contents tape / TTT-Linear as KDA replacement | copy ablation no-op, read share 0.03%; TTT ~= gated delta (<1pt) | MEASURED EXPERIMENTAL-TECH-SPECS §4,§8 |

---

## 3. Training phases for the first model

### 3.1 Phase 0 — decisive loop A/B/C/D (~3 GPU-h, pre-registered, LOOP-PRELUDE §d)

Arms at the shipped 600M shape, isoFLOP = 491.5M layer-applications (DESIGN arithmetic):
A plain P1 (32.77M tok), B loop P2 (21.37M), C loop P3 (15.85M), D = C + FERN anchor (isoFLOP vs C).
Optional diagnostic A' (P1 + AttnRes, no loop) separates "AttnRes hurts" from "loop hurts".
External verifier (`verify/loop_prelude_check.py`, DESIGN): mixer/gate numpy oracle (<1e-5),
init-identity bitwise test, message-blocked identity, counters audit, pass-curve probe
R in {1,2,3,4,8,16,32}, QAT-exclusion audit. Any zero counter = run void, not a pass.

Pre-registered gates (no retuning, seed 7):
- **G-pay:** B <= A-0.02 AND C <= A-0.02 held-out BPB at isoFLOP.
- **G-flat:** bits(R32)-bits(R3) <= +0.02 on the trained-pass arm (the gate LOOP-H and FERN-B failed).
- **G-supervision:** per-pass CE strictly decreasing (`CE_1>CE_2>CE_3` for C), each counter > 0.
- **G-gate:** `mean|gamma|` > 0.01 at end; `loop_fwd` = steps x (P-1); `scan_carry` = 0.
- **G-anchor:** adopt anchor iff BPB(D) <= BPB(C)-0.005; within ±0.005 drop it.
- **Kill:** B and C both fail G-pay => loop line closes for our stack, ship V1-plain.
  Pay-but-not-flat also does not rescue the line.

**Prep checklist (§e of LOOP-PRELUDE) — honest state, all TODO before any Phase-1 launch:**
- [ ] Data manifest verified: both bins nonzero, exact token counts + sha256 recorded;
  heldout denominator = manifest tokens, never a config guess. (Known discrepancy:
  FIRST600M-SMOKE used hard15/2.0B train vs config's data-pretrain-bound — resolve first.)
- [ ] Tokenizer marker probe: ids 32768..32772 round-trip, appear in corpus sample at expected rate.
- [ ] Smoke BPB@200 re-derived from the actual journal (brief's 9.47 not relocated locally — unverified).
- [ ] Graph/FLA timing drill: 200-step timing on the launch card; re-prove graph capture
  (shipped config segfaulted, §1.4 ⚠️) before committing any token budget to graph rates.
- [ ] Checkpoint/resume drill: 100 steps -> kill -> resume -> assert step/LR/loss continuity.
- [ ] Eval contract fixed: heldout batch ids + byte denominator (`bytes_per_token=3.63578`)
  in manifest; BPB always reported with batch count (2 batches is below gate noise).

### 3.2 Phase 1 — pretrain (tokens budget chosen after Phase 0)

Variant choice is Phase 0's output, not a preference: plain if loop fails any gate,
loop P2 or P3 iff it passes G-pay + G-flat + G-supervision + G-gate (anchor iff G-anchor passes).

| budget | V1-plain eager/graph | V1-loop P2 eager/graph | V1-loop P3 eager/graph |
|---|---|---|---|
| 500M tokens | 16.9h / 15.0h DESIGN | 26.0h / 23.0h DESIGN | 35.0h / 31.0h DESIGN |
| 2B tokens | 67.8h / 59.9h DESIGN | 103.9h / 91.9h DESIGN | 140.1h / 123.9h DESIGN |

Recommendation (DESIGN): budget **500M tokens first** (~0.7-1.5 days wall by variant) as the
first full model; 2B is the scale-up decision taken only after Phase-2 pass@k re-measurement
shows the pretrain is the binding constraint (else tokens are spent better on SFT data).
LR schedule: WSD shape carried from smoke (warmup 0.02, min_lr_ratio 0.1, MEASURED `:50-52`)
with peak LR set by a short LR probe on the launch card — the smoke 5e-6 is a fit-probe value,
not a production LR (DESIGN honesty: do not inherit it silently). Eval cadence: heldout BPB
every eval_every on fixed batch ids, checkpoints at ckpt_every intervals, resume drill (§3.1)
executed once mid-run on a throwaway copy before the run is load-bearing.
Data manifest + tokenizer probe (§3.1 checklist) are launch blockers, not paperwork.

### 3.3 Phase 2 — SFT search/tool data, then re-measure pass@k (no RL before the gate)

Composition (R25/R1-pattern, RESEARCH50-rlvr-recipe §2): rejection-sampled trajectories from
the current checkpoint (checker exit-0 only, no judge), oracle synthetics >= 15% of supervised
tokens, replay 0.25, restart SFT from the pretrain base each round (not from the sampler),
difficulty curriculum = oracle-generated easy variants per family until per-family train
pass@1 enters the 20-80% band. Families without a clean own-oracle are excluded by the
license gate — an oracle we cannot legally/semantically trust is not approximated.
Search/tool split (PAPER Parallel lesson): the SFT mix is dominated by search-behaviour
trajectories (query, read, verify, cite) rather than knowledge-stuffing, because at our
scale search behaviour is the measured lever and knowledge-in-weights is weak (PAPER).
Gate before any RL: re-measure pass@1/8/64 per family, train and heldout separate.
RL-1 (verbatim, RESEARCH50-rlvr-recipe §1): train pass@1 >= 20% AND pass@8-pass@1 >= 10pts.

### 3.4 Phase 1.5 (optional) — MoE prune+heal: honest skip argument at 650M

Inkling pruned 384->128 experts and healed with 1T tokens before SFT/RL (PAPER) — a
data budget larger than our entire program at 26B-class scale. At 650M dense (E=1) there
is nothing to prune; adopting a routed MoE first (E=128,k=4 pilot shape, staged-MoE §4)
to then prune it buys a second full training bill (heal >= pretrain tokens by Inkling's
ratio, PAPER) for a gain measured only at their scale. **Decision: skip prune+heal in V1.**
It re-enters only if the staged-MoE pilot (§2) adopts MoE on its own isoFLOP gate, and
then as its own pre-registered experiment with heal tokens budgeted up front.

### 3.5 Phase 3 — RL only if the gap exists

If after Phase 2 the RL-1 gate passes (gap >= 10pts), run the DAPO-style GRPO spec
(RESEARCH50-rlvr-recipe §3: token-level loss, dynamic sampling, clip-higher 0.2/0.28,
rule-based reward only, G=16) as a 200-step pilot with a pre-registered keep/kill.
If the gap stays 0, stay in SFT (more oracle data is the proven lever) — GRPO on a
5-34% pass@1 policy with zero gap burns rollouts to learn nothing (MEASURED §0 there).

---

## 4. Eval & claims discipline

- **Heldout BPB:** denominator = manifest tokens/bytes (§3.1), batch count attached to every
  number. A BPB without its denominator is not a result. 0.000 without an explicit "empty"
  is an error, never a score.
- **Search-task eval (Parallel-style, our tasks):** same task identities, with-search vs
  without-search arms; report the **lift** (with - without), not the absolute. The lift is
  the claim the architecture/SFT is supposed to move (PAPER Parallel).
- **pass@k discipline:** pass@1, pass@8, pass@64 per family, train/heldout separate.
  The RL decision reads the **gap**, not the level (§3.3 gate).
- **No-CoT serial-reasoning probe (only if loop adopted):** variable-pass eval R=1..10 on
  serial-reasoning tasks without chain-of-thought (Inkling varloop lesson, PAPER:
  16s@1pass -> 37s@3passes horizon). This is also the G-flat probe's task-level twin.
- **Public numbers only from journals:** every claimed number cites a run journal row or a
  named MEASURED file. Brief-supplied numbers stay tagged MEASURED(brief) until relocated.

---

## 5. Scaling path on the same card

Ceiling arithmetic (DESIGN from measured/brief inputs): static 8.01 B/p adopted Tier-2
(MEASURED(brief)); peak 16.5 B/p at 650M (10 GiB, MEASURED(brief) / DESIGN division).
Usable budget ~14.9 GiB (16GB card minus runtime headroom, DESIGN assumption stated).

| scale | static (DESIGN) | peak estimate | verdict |
|---|---|---|---|
| 650M (V1) | 4.85 GiB | ~10 GiB MEASURED(brief) | proven fit |
| 1B | 7.46 GiB | ~13-15 GiB DESIGN (static + activation/grad overhead scaled from 650M gap) | fits, narrow; first scaling target |
| ~1.5B | ~11.2 GiB | ~15-16 GiB DESIGN | ceiling class — activation headroom gone; needs the §3.1 timing drill re-run |
| 3B | 22.4 GiB | > card | **monolith NO** (staged-MoE accounting: 3B monolith blocked at 23.05 GiB states MEASURED; staged <=~8.5 GiB/stage ESTIMATE) — staged/sharded or offload required, quality gated by the §2 pilot |

What changes at 1B: width/depth only (same fields, same pattern, same quantisation) —
the smoke config's own scaling recipe (MEASURED `:1-9`). What must be **re-proven at each
scale**, never assumed by extrapolation: (1) graph capture completes and matches eager
loss (the 2026-12-16 segfault is the standing warning); (2) peak GiB on the launch card
at the production seq/batch, via the 200-step drill; (3) if loop adopted: G-flat and the
pass curve at the new scale (flatness was scale-sensitive in every local failure);
(4) if indexer/sparse anything is ever revisited: the GQA-SHARP protocol on the new
checkpoint (currently closed, §2.1). At 3B the staged pilot's quality gate is the
blocker, not VRAM: staging buys feasibility, zero FLOP savings (MEASURED staged-MoE §0).

---

## 6. Recommendation and top risks

**Ship order: Phase 0 (§3.1, ~3 GPU-h) -> V1-plain at 500M tokens as the safe first model,
with V1-loop P2 substituted iff Phase 0 passes all gates.** Arithmetic behind the choice:
plain 500M = 15.0-16.9h wall (DESIGN from MEASURED(brief) rates) vs P2 23.0-26.0h and
P3 31.0-35.0h. The loop's extra wall is justified only by G-pay (>=0.02 BPB at isoFLOP,
i.e. at equal wall) — PAPER gains (1.51-1.91x compute-equivalent, Inkling) are vendor
ladder fits, not our measurements, and GLM's own admission (loop-from-scratch lags) is
the counter-evidence. Our local loop record is four failures (LOOP-H G1, FERN-B G1,
DEEP isoFLOP loss, priced-exit collapse — all MEASURED §2.1); the bundled
prelude+AttnRes+gamma=0 design is genuinely different machinery, which is exactly why
Phase 0 exists and why its kill rule is pre-registered.

**Top-3 risks:**
1. **Graph capture is unproven on the shipped config** (segfault 2026-12-16, MEASURED
   config comment) — every graph tok/s number in this doc is MEASURED(brief) until the
   §3.1 drill re-proves it. Eager rates are the planning basis.
2. **Loop flatness recurs at scale** — anchoring fixed level/RMS locally but never the
   bits slope (MEASURED +0.0283); if AttnRes+gamma also fails G-flat, the loop line
   closes and the program is a plain-model program (acceptable, pre-decided).
3. **SFT data, not architecture, is the binding constraint on usefulness** — pass@8-pass@1
   gap = 0 locally (MEASURED) means RL is refused and search behaviour depends entirely on
   Phase-2 oracle data quality/licence. A perfect backbone with no search SFT still
   scores no-search-level on agentic tasks (PAPER Parallel).

## Sources
Local MEASURED: `wt-v3/configs/train600m_smoke.toml`; `train/research/LOOP-PRELUDE-TRAINING-SPEC.md`
(§a-§f, arms A-D, gates, §e checklist); `FERN-LOOP-SPEC.md` (§7 arms A/B results);
`RESEARCH50-optimizer-memory.md` (GaLore/ternary/int8 protocol numbers);
`RESEARCH50-rlvr-recipe.md` (RL-1 gate, Phase A/B); `RESEARCH50-staged-moe.md` (feasibility + pilot);
`EXPERIMENTAL-TECH-SPECS.md` (DEQ/JEPA/MTP/CSA/tape/TTT verdicts); `SGF-LONGCTX-SPEC.md`;
`INFINITE-CONTEXT-LSA-MSA2.md` (LSA closed, GQA-SHARP anchors); `SWAP-FULLSUITE.md` (graph/FLA context).
PAPER: Inkling 2 Mini + Goodfire interpretability appendix; GLM-5.4 (PAPER-2° partition);
Kimi AttnRes arXiv:2603.15031; FERN-Looped-LM README; Parallel leaderboard (brief).
MEASURED(brief): 650M rates/peak (8,195 / 9,270 tok/s, ~10 GiB), 191M graph+FLA 28,141 tok/s,
Tier-2 adopted 8.01 B/p + ternary-master 98.71% FAIL, LSA mass 0.838 CLOSE, SGF REAL-FIELD-DEAD.

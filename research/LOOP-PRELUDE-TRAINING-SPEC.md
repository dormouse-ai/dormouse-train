# LOOP-PRELUDE-TRAINING-SPEC: training a loop+prelude model after our loop line failed

**Status: DESIGN spec, read-only. No code changed, no run launched.**
**Question:** how to prepare to TRAIN a loop+prelude architecture (Inkling 2 Mini /
GLM-5.4 style) given our own loop line failed (§b).

Evidence tags, per number: **PAPER** = primary source claim, not reproduced here
(**PAPER-2°** = secondary/figure-derived); **MEASURED** = local number with
file:line; **MEASURED(brief)** = supplied in the task brief, not relocated locally;
**DESIGN** = proposed here, unmeasured; **SILENT** = primary source does not state it.

## 0. What the primaries actually say (source audit)

| source | access | tag |
|---|---|---|
| Thinking Machines, "Introducing Inkling 2 Mini" (Nov 20, 2026) | fetched in full | PAPER |
| Goodfire, "Interpreting Inkling 2 Mini" (Nov 20, 2026) | fetched in full, incl. architecture appendix | PAPER (interpretability claims correlational) |
| Kimi Team, Attention Residuals, arXiv:2603.15031 | abstract fetched | PAPER |
| Z.ai, "GLM-5.4: Toward Generalized Coding with Our First Loop Transformer" | direct fetch returned empty; text via z.ai-domain search extract + docs.z.ai mirror | PAPER (with access caveat §f) |
| GLM-5.4 layer partition 26/28/24, 128-token window detail | Raschka llm-architecture-gallery + llm-stats, reading Z.ai's figure (no config/weights published) | PAPER-2° |
| FERN-LOOP-SPEC (local) | read in full | MEASURED (local arms §7 there) |

Inkling (PAPER): 24 layers = 4 blocks × 6; prelude (block 1) and final block (block 4)
run once; middle blocks 2&3 weight-shared ×3 passes (48 layer applications from 24
stored layers). Every pass starts from the prelude output; passes 2-3 also read the
previous pass's middle-block output as a "message", merged by a learned gate that
**initially blocks the message entirely (gain 0), so each loop starts identical to a
non-looping model, and the gain grows during training**. Attention Residuals: no single
residual stream; each block keeps a running sum of its own sublayer outputs starting at
zero, and each sublayer reads a learned softmax mix over earlier block sums
(finished blocks, current running sum, embedding block `v0`). NVFP4 experts on all
passes, MXFP8 in the last 4 layers; pruning (384→128 experts) + 1T-token healing before
SFT/RL (2.2T tokens RL). Claims: looping >50% more compute-efficient at matched loss on
their scaling ladder (non-loop branch cost 7.5% less to train, needs >1.5× compute to
match held-out loss); at step 2000, middle-loop compute-equivalent gain **1.51–1.91×**
vs last-loop **1.24–1.36×** (3 evaluations, equal training compute); variable-loop
variant (trained 1–5 passes, mostly 3) keeps improving on serial-reasoning to 10 passes,
no-CoT time horizon 16s@1pass → 37s@3passes.

Goodfire appendix (PAPER, exact formulas): depth mix `x = Σⱼ αⱼ v̂ⱼ`,
`αⱼ = softmaxⱼ(qᵀv̂ⱼ/√d)`, `v̂ⱼ = vⱼ/RMS(vⱼ)`; sublayer receives `RMSNorm(x)`.
Cross-loop message per input `s∈{Q,K,V,MoE}`: `m_s = Σⱼ∈{2,3} βⱼ v̂ⱼ[t−1]` with own
query `u_s`. Mix-in: `z = P[RMSNorm(x); RMSNorm(m)]`, `P∈R^{64×2d}`;
`κ = 1 − tanh(Fz)`, `γ = tanh(Gz)`, `F,G∈R^{d×64}`; `x' = κ⊙x + γ⊙m`.
Observations (correlational): depth attention is sliding-window-like toward recent
blocks; block 3 almost always reads its own previous pass; coordinate 2027 carries
~46% of squared norm and writes the block-3 routing signal (histogram-level evidence,
13,233 tokens) — treat as hypothesis, not mechanism to copy.

GLM-5.4 (PAPER via z.ai extract): loops 28 layers ×2 iterations after **continued
training from pretrained GLM-5**, with their explicit admission that loop-from-scratch
lags unshared models at matched pretraining compute. Gated progressive updates:
independent per-token gate per pass, pass 1 writes conservatively (small gates), pass 2
opens fully, harder tokens write more at pass 1. Hybrid KV: pass 2 reuses pass-1
(sparse-selected) KV plus its own 128-token sliding window (128-token figure PAPER-2°).
Sparse-attention indices computed once, reused pass 2 at ~zero measured cost (their
claim). 30B iso-parameter ablation at only ~+10% training compute (after 200K
long-context SFT): gains concentrated in math/science/long-context, output length
−10–14% on most benchmarks. Partition 26 prelude / 28 loop / 24 coda = 106
applications from 78 stored layers (PAPER-2°, figure reading; §f).

Kimi AttnRes (PAPER, abstract): PreNorm residual accumulation with unit weights causes
uncontrolled hidden-state growth, diluting each layer's contribution; AttnRes replaces
it with softmax attention over preceding layer/block outputs, learned input-dependent
weights. Block AttnRes partitions layers into blocks to bound memory/communication.
Integrated into Kimi Linear (48B total / 3B active), pretrained on 1.4T tokens,
"mitigates PreNorm dilution, more uniform output magnitudes and gradient distribution
across depth" (their wording).

## (a) Architecture mapping onto OUR stack

### (a.1) Where we are (MEASURED, wt-v3)

- Shipped 600M smoke config: 15 layers, d1280, pattern kda,kda,gqa (`expand_pattern`
  ×5), vocab 32773, seq 2048, `loop_passes = 1` (`wt-v3/configs/train600m_smoke.toml:13-37`).
  **The shipped loop is OFF**: `loop_passes=1` builds no gates (`model/model.py:61`).
- Defaults if enabled: window `loop_start_frac=0.25`, `loop_end_frac=0.75`
  (`config.py:71-72`), gate `β=clamp(σ(Wh+b+exposure),0.05,1)` with `W,b` zero-init
  (`model/loops.py:59-64,77-81`), exposure curriculum −2.2→+2.2 (`config.py:73-74`,
  moved by `model.py:124-131`).
- Loop semantics today: `h ← h + β(window(h) − h)` per extra pass (`loops.py:212`),
  window re-run on the blended stream (`loops.py:170-211`). No prelude re-injection,
  no block-output memory, no message.
- Block internals: pre-norm fused residual, both sublayer outputs collapsed into one
  stream (`model/block.py:301-303`: `x + mlp(norm2(...))` after `x + attn(...)`),
  so there is **no sublayer-output tap** to build block sums from.
- Two mechanisms share the `loop_passes` knob and must not be conflated (DESIGN rule):
  (i) weight-shared loop passes (`run_loop`, `loops.py:137-221`), where the loop path
  passes `carries=None` so **KDA state resets every pass** (`loops.py:130-133`);
  (ii) `loop_scan`, which slices the *sequence* into `loop_passes` tiles and carries
  KDA state across slices (`model/model.py:248-262`, `model/scan.py:29-79`).
  The prelude-loop design below uses (i) only; `loop_scan=false` is mandatory
  (it is already refused/incompatible in the full-loop checkpoint path,
  `model.py:323`).

### (a.2) Concrete partition for the 15-layer stack (DESIGN)

Reuse existing window knobs (`loop_start_frac/end_frac`, `config.py:71-72`):

| segment | layers | runs | AttnRes block |
|---|---|---|---|
| prelude | 0–3 (4L) | once | B1 |
| loop (shared) | 4–11 (8L) | P times | B2 (4–7), B3 (8–11) |
| coda | 12–14 (3L) | once | B4 |
| embedding | — | — | B0 `v0=RMSNorm(e_x)` (Goodfire notation) |

Config: `loop_start_frac=4/15≈0.267`, `loop_end_frac=12/15=0.8`. Layer applications
per token: P1=15 (1.00×), P2=23 (**1.533×**), P3=31 (**2.067×**) — matches
`config.loop_factor` arithmetic (`config.py:89-92`). This mirrors Inkling's
"middle-loop beats last-loop" result (middle 12 of 24 looped there; ours 8 of 15).

### (a.3) Module plan (DESIGN, with anchors)

1. **`model/block.py` — add sublayer tap (~40 LOC changed).** New
   `run_parts(x, counters, state0) -> (o_attn, o_mlp, state)`; refactor `run`
   (`block.py:293-303`) to call it and sum, so the plain path is unchanged.
   `run_pure` (`block.py:305-314`) stays for old probes.
2. **`model/loops.py` — new `AttnResLoop` module (~250 LOC), replacing `LoopGates`
   for loop arms.** Per sublayer site in B2/B3 (16 sites at 8 loop layers × 2
   sublayers) plus B4 entry and final-output reader:
   - depth reader: learned query `q∈R^d`; `α=softmax(qᵀv̂ⱼ/√d)` over
     `{v0, v1, …, completed blocks of current pass, running sum v_b^{(ℓ)}}`
     (Goodfire appendix formula, PAPER).
   - cross-loop reader (loop layers only, passes ≥2): queries `u_s`,
     `s∈{attn-Q, attn-K, attn-V, mlp}` (our analogue of Goodfire's Q,K,V,MoE —
     the attn sublayer consumes message-mixed inputs at Q, K, V projections
     separately, hence 3 readers there + 1 for mlp).
   - gate: `z=P[RMSNorm(x);RMSNorm(m)]` (`P∈R^{64×2d}`), `κ=1−tanh(Fz)`,
     `γ=tanh(Gz)`, `x'=κ⊙x+γ⊙m` (PAPER formula). **Init: `P` small-random,
     `F=0`, `G=0`** (DESIGN): then `γ≡0`, `κ≡1` exactly at init (message blocked,
     Inkling identity), while gradients to `G` (via `z≠0`) and then `P` are nonzero.
     All-zero init would deadlock (`∂γ/∂G∝z=0`, `∂γ/∂P∝G=0`).
   - Param cost (DESIGN arithmetic): per site `P` 64·2·1280=163,840 + `F,G`
     2·1280·64=163,840 → 327,680/site × 16 sites ≈ **5.2M params** at d1280,
     plus trivial reader vectors. Acceptable vs 650M.
3. **`model/model.py` — `_hidden` rewrite for loop arms (~150–250 LOC).**
   Current single-stream loop over `self.blocks` (`model.py:263-289`) becomes:
   embed → `v0`; prelude B1 (plain residual internally, block sum `v1=Σ o_w`
   captured from `run_parts` — DESIGN deviation: prelude keeps plain PreNorm
   internally, AttnRes governs reads *from* B1 onward); for pass `t=1..P`:
   loop blocks B2,B3 with per-pass block sums `v2[t],v3[t]`, message
   `m` from `v2[t−1],v3[t−1]`; capture `x0 = v1` (prelude output, reused every
   pass — this is also the FERN anchor object, §b); coda B4 reads mix over
   `{v0,v1,v2[P],v3[P],running}`; final output = depth mix over `v0..v4` →
   `RMSNorm` → head (Goodfire "Output", PAPER).
   Existing `_aux` list (`model.py:70,141-146`) carries per-pass CE terms (§c).
   Checkpointing: existing per-block checkpoint (`model.py:170-186`) and
   full-loop segment (`model.py:345+`) stay valid if block-sum tensors are
   treated as segment inputs/outputs — flag: segment replay must recompute
   readers identically (pure functions of block sums, no host state).
4. **`config.py` (~30 LOC):** `loop_prelude_frac` derived from existing
   start/end fracs (no new knob needed beyond validation), `attnres: bool=False`,
   `loop_pass_ce_weights` tuple, refuse `attnres && loop_scan` at validation
   (`config_validate.py` pattern at :110-131).
5. **Trainer (~60 LOC):** per-pass CE counters + gate telemetry (§c, §d);
   existing `loop_fwd` counter/arm (`model.py:148-168`, `loops.py:150`) extended
   to count `attnres_msg` applications and `gate_gamma_absmax/mean`.
6. **`verify/` external checker (~200 LOC, §d):** numpy mixer/gate oracle +
   init-identity test. Outside engine imports, JSON verdict.

Total DESIGN estimate: **~500–700 LOC** across 5 files + verifier, no kernel changes.

### (a.4) KV / state implications per pass (DESIGN)

- **GQA layers (5 of 15): forced recompute in training.** Each pass re-runs the
  block on the full sequence (current `pass_stream`, `loops.py:115-133`).
  `Block.forward_with_kv` exists for pass-1-KV reuse (`block.py:328-339`) but
  is GQA-only and inference-shaped; GLM-style reuse (pass-2 own 128-token
  window + pass-1 sparse KV, PAPER) is a *serving* optimization — defer until
  a cached decode path exists. Training cost is FLOPs, not stored KV.
- **KDA layers (10 of 15): state resets per pass** (current loop-path behavior,
  `loops.py:130-133`). DESIGN semantics: each pass is a fresh recurrent scan
  over the same tokens from `state0=None`, because every pass re-reads the
  prelude output — carrying KDA state across passes would double-integrate the
  same gist (a Clock-2 channel, FERN-LOOP-SPEC §1.4). Per-pass reset is also
  what makes the init-identity (§d) bitwise-exact. `scan_carry` counter
  (`loops.py:126-129`) must read 0 in loop arms — assert it.
- **AttnRes memory:** block sums `v0..v3` per pass, `[B,S,d]` each. At
  B=1, S=2048, d=1280, bf16: 5.24 MB per tensor, ~21 MB for all four — trivial
  next to activations (DESIGN arithmetic). The real cost is autograd holding
  sublayer outputs under checkpoint replay, already paid today.

## (b) Why our loop failed vs why theirs works — mechanism diff

Local failures (MEASURED): LOOP-H proto G1 FAIL, bits(R32)−bits(R3)=+0.0358 > 0.02,
4500 steps (`RESEARCH50-loops-scale.md:308-315`); FERN anchor arm B improved absolute
bits 4.57→2.86 and RMS ratio 1.128→1.001 but still failed G1 flatness +0.0283
(`FERN-LOOP-SPEC.md:287-305`); production-form substrate lost to DEEP at iso-applications
by +0.188/+0.372 BPB (`LOOP-REALTEXT.md:89-93` via `RESEARCH50-mor-revival.md:94-101`);
priced/adaptive exits collapsed to pass 1 at 100% (`ADAPTIVE-LOOP.md:133-147` via
`RESEARCH50-mor-revival.md:62-80`).

| mechanism | ours (prod loops) | Inkling / GLM (PAPER) | consequence |
|---|---|---|---|
| prelude re-injection | **absent**: pass input = blended previous output `h` (`loops.py:212`); no `x0` argument in `run_loop` (`loops.py:137-142`); FERN §1.1 verified prod has no anchor at all | prelude output feeds **every** pass; passes 2-3 additionally read previous-pass message | our passes drift input-independently (direction contraction, cos 0.9988 `LOOP-REALTEXT.md:137-149`); theirs re-anchors content each pass |
| residual | unit-weight cumulative PreNorm stream (`block.py:302-303`) | AttnRes softmax mix over block sums (Kimi PAPER: unit accumulation dilutes per-layer contribution, hidden-state growth uncontrolled) | our Clock-2: RMS 4.4→120.7 over P1→P32 (MEASURED, `LOOP-REALTEXT.md:137-149`) |
| message gate at init | **absent-as-zero**: β floor 0.05 forced write (`loops.py:32,81`), exposure −2.2 gives β≈0.10 not 0 (`config.py:73`); loop shock from step 0 | gain **exactly 0 at init**, grows during training (Inkling PAPER); GLM pass gates learned small-first/full-second (PAPER) | our step-0 function is already a different (worse) model; theirs starts as the non-loop twin |
| supervision | final-only CE in trainer (no `on_pass` loss use in `train/`; LOOP-H proto per-pass CE counter = 0, `RESEARCH50-loops-scale.md:301`); priced exits collapse (MEASURED §b above) | **SILENT** — neither blog states auxiliary per-pass CE. Do not claim they use it. | our collapse evidence is about *priced/adaptive* supervision (MoR line), not fixed-pass final-only CE; local cure prescribed is uniform per-pass CE independent of any router (`RESEARCH50-mor-revival.md:154-166`) — adopted as DESIGN in §c, not as PAPER fact |
| from-scratch vs continued | from scratch (all local loop runs) | GLM: **continued from pretrained**, loop-from-scratch lags at matched compute (their admission, PAPER). Inkling: loop trained as a ladder rung from their mainline recipe (PAPER describes ladder comparison; "continued conversion" not claimed) | GLM's admission is evidence *against* naive from-scratch looping at large scale; Inkling's ladder is evidence it can work from-scratch at ladder scale with gate-init+AttnRes. Both readings kept in §c/§f |
| pass-index leaks | per-pass gates/embeds in sandbox (`FERN-LOOP-SPEC.md:87-99`); prod `LoopGates` is one Linear per extra pass (`loops.py:59`) | readers are pass-invariant (same weights each pass; message carries pass info via content) | ours encodes "which iteration" explicitly — the FERN Clock-1 audit target |

FERN anchor note (MEASURED): zero-homogeneous `x0` re-injection alone fixed RMS and
divergence but not the bits slope (+0.0283) — anchoring is necessary-looking, not
sufficient locally. The prelude+AttnRes+gated-message bundle differs from FERN in the
*read* path (learned mix over blocks, message only via gated channel), which is the
untested part (§d).

## (c) Training curriculum (DESIGN, choices stated)

- **Passes schedule: fixed P per run, from step 0. No warmup phase, no forced
  pass ramp.** Justification: with γ=0 init the step-0 function equals the P1 twin,
  so there is no shock to warm up from (Inkling's stated purpose, PAPER); GLM's
  continued-training route does not apply to our from-scratch 600M (we have no
  pretrained twin to convert — creating one is arm A's job anyway). The experiment
  (§d) fixes P=2/P=3 per arm; a production ramp (P2→P3 mid-run) is a *separate*
  unmeasured knob, not folded into the decisive test.
- **Gate: learned, not forced.** Replace the exposure-bias curriculum
  (`model.py:124-131`, −2.2→+2.2) with the learned γ gate (`G` zero-init, §a.3).
  The old forced curriculum exists to soften our nonzero-β shock; with exact-zero
  init it has nothing to do. Keep `LoopGates` only for the no-loop control's
  historical comparability (arm A builds none).
- **Per-pass CE weights (DESIGN):** final pass 1.0, earlier passes 0.5 each
  (P3: `[0.5, 0.5, 1.0]`), applied through coda+head at each pass exit
  (coda-lens style readout is *not* used; the actual coda runs on the running
  state per pass — extra head cost is chunked via existing `loss_chunk`,
  `model.py:81`). Rationale: local evidence that uniform per-pass CE is the
  antidote to utility-never-forms collapse (`RESEARCH50-mor-revival.md:154-166`),
  and final-weight dominance keeps the trained objective the real one.
  Pre-register: if per-pass CE is suspected of diluting, the ablation is
  weights `[0,0,1]` — but that is a second experiment, not a retune of §d.
- **LR for gate/mixer params (DESIGN):** same LR as backbone, **no weight decay**,
  in the no-decay partition of the existing decay split
  (`train/checkpoint.py:730-801` param-group partition). Zero-init `G` means γ
  moves only as fast as its gradient × LR allows; monitor `mean|γ|` per pass
  (counter, §d gate). Inkling/GLM gate LR: SILENT in both primaries.
- **When to enable loop (DESIGN):** step 0 (above). The GLM evidence for
  "convert after pretraining" is recorded as risk §f, not adopted: our decision
  problem is precisely whether from-scratch looping pays at our scale, and the
  Inkling ladder is the only PAPER evidence at from-scratch conditions.
- **NVFP4 path unchanged (DESIGN no-op):** same blocks, same passes, same
  ternary/NVFP4 read (`train600m_smoke.toml:24-26`); AttnRes readers/gates are
  small dense fp32/bf16 params outside the QAT ternarization (exclude
  `attnres`/`loop` parameter names from `native_ternarize`, `block.py:262-270`
  pattern — must be verified in unit test, §d verifier item 6).

## (c2) FERN overlay on the Inkling/GLM recipe

Question: can FERN's three mechanisms (zero-homogeneous anchor; measure-balanced
dual-bank KV, `-ln2` overlap; hole-free adaptive depth — PAPER, FERN README via
`FERN-LOOP-SPEC.md:13-25`) be layered on the §a prelude+loop+AttnRes+gated-message
recipe, and what does each buy? Local measured basis (`FERN-LOOP-SPEC.md:275-305`,
proto `train/tools/loop_h_proto.py --fern-anchor`, 4500 steps, seed 0): arm B
(+anchor) vs arm A (OrthoInj): bits R3 **2.8554 vs 4.5664**, final loss
**1.1016 vs 3.0229**, RMS32/3 **1.001 vs 1.128**, divergence@32 **0.816 vs 0.186**,
BUT G1 flatness **FAIL d8=d32=+0.0283** (gates ≤0.01/≤0.02); post-training
scale-invariance deviation ≤8.8e-05 (eps-level, MEASURED). Arm C (dual-bank)
**NOT RUN** — proto `LoopBlock` has no KV-cache interface
(`FERN-LOOP-SPEC.md:307-312`). All local FERN numbers are synthetic-proto scale
(d160-class, ≤9-token sequences); transfer to real-text BPB is DESIGN/unproven.

### 1. Anchor vs Inkling prelude-feeds-every-pass: complementary, not redundant

- **Inkling prelude feed (PAPER):** every pass *starts its input* from the raw
  prelude output `v1`. It resets the content being refined each pass, but it
  does **not** normalize anything about the pass-to-pass state: the message
  `m` (previous-pass block sums) enters via κ/γ mixing (Goodfire formulas, §0),
  whose magnitude follows whatever the previous pass produced.
- **FERN anchor (PAPER form, our measured form `FERN-LOOP-SPEC.md:278-280`):**
  `s_t = x0 + ‖x0‖_rms · W_h · RMSNorm(h_t)`, `x0` = prelude output, `W_h`
  zero-init. This injects the *current* loop state `h_t` back into the anchor
  frame, **scale-invariantly**: `s(αh)=s(h)` for α>0 (up to RMSNorm eps;
  measured deviation ≤8.8e-05, §above). Norm drift across passes is bounded
  by construction — `‖s_t‖` is set by `‖x0‖_rms`, not by accumulated `h`.
- **Combined (DESIGN):** anchor-normalized message/prelude mixing — the
  message entering the γ gate is built from anchor-framed block sums instead
  of raw block sums. Inkling's feed fixes *where each pass starts*; the anchor
  fixes *what scale the carried state has when it arrives*. Orthogonal channels.
- **Measured evidence for the scale channel (MEASURED, proto):** RMS32/3
  1.001 vs 1.128, divergence@32 0.816 vs 0.186, absolute bits R3 2.8554 vs
  4.5664. But G1 flatness still failed: bits stepped **+0.0283 from R3→R8**
  then flat to R32 (`FERN-LOOP-SPEC.md:292-300`). Named risk (DESIGN): the
  anchor stabilizes the *level* of the pass curve, not its *depth slope* —
  plausibly the anchor itself causes the R3→R8 step (anchored state at trained
  depth differs from anchored state at extrapolated depth). Hypothesis to
  test in §d: **AttnRes+gated message is the component that must fix
  flatness; the anchor alone demonstrably does not** (our own G1 record).

### 2. Dual-bank KV (`-ln2` overlap, O(L+W) constant)

- **What it gives (PAPER FERN; PAPER GLM analogue):** constant KV memory at
  arbitrary inference pass count (train 3, run 10 — the Inkling varloop regime,
  §0), instead of one full KV cache per pass. GLM-5.4 is the production
  analogue at fixed P=2: pass 2 reuses pass-1 sparse KV + own 128-token window
  (PAPER-2° §0), index reuse at ~zero cost (PAPER). FERN's `-ln2` overlap bias
  makes the two-bank softmax exactly equal the single-bank one at step 0
  (MEASURED-verifiable algebra, `FERN-LOOP-SPEC.md:149-153`).
- **What it does NOT give:** any training-FLOPs reduction. Training recomputes
  attention per pass (§a.4); dual-bank saves *serving* memory/bandwidth only.
  It also only matters once the model is *run* at pass counts beyond trained
  depth or with per-token early exit — neither is in the §d training arms.
- **Where it still matters in our hybrid (DESIGN):** KDA layers (10/15) have an
  O(1) recurrent gist state — there is no KV bank to balance, dual-bank is
  vacuous there (FERN-LOOP-SPEC §2 row 4). GQA layers (5/15) are where pass-2
  KV reuse lives: a faithful version needs `Block.forward_with_kv`
  (`block.py:328-339`, GQA-only, KDA refuses at :336) wired across passes plus
  the §d step-0-equivalence verifier *before* any training claims. That's
  Arm E below — honest NOT_RUN until the interface exists.

### 3. Hole-free adaptive depth

- **Serving-side only as specified (PAPER FERN):** halted tokens exit the live
  bank but stay readable in the frozen bank (weight 0.5→1), zero learned
  parameters, zero ponder term; trained at fixed T≤4, exit is an inference
  rule (`FERN-LOOP-SPEC.md:66-68`). Hole-free readability fixes the *cost* of
  exiting (PAPER hard-token loss 0.0019 vs 0.3072 nats), not the *incentive*.
- **Interaction with our supervision-collapse history (MEASURED):** priced soft
  halting collapsed to exit@1=100% at 300 steps (`ADAPTIVE-LOOP.md:133-147`
  via `RESEARCH50-mor-revival.md:62-80`); learned `loop_loss_weight` was driven
  0.5→0.05 floor (`SELFHPARAMS-REFUTED` via `RESEARCH50-mor-revival.md:84-90`).
  **Guard (DESIGN, mandatory):** any *trained* per-token exit in our stack
  requires the §c per-pass CE (uniform, router-independent,
  `RESEARCH50-mor-revival.md:154-166`) plus quota-style pricing outside the
  differentiable path — never a joint `Σ w_t·CE_t + λ·E[passes]` loss.
  Inference-only hole-free exit on a fixed-pass-trained model (FERN's form)
  carries no such risk and needs no guard beyond the §d verifier's no-hole
  coverage check.

### 4. Bottom line (numbers tagged)

Measured locally (proto, synthetic): the anchor is a large *level* win —
bits R3 −1.71, final loss −1.92 nats, RMS ratio 1.001 vs 1.128, divergence
0.816 vs 0.186 (MEASURED) — and a verified *scale-invariance* (≤8.8e-05,
MEASURED). It does **not** buy depth flatness (+0.0283 G1 fail, MEASURED),
and dual-bank/hole-free are unmeasured locally (Arm C NOT_RUN, MEASURED
as absence). Projected on the Inkling recipe (DESIGN): anchor-on-message
should remove the norm-drift channel that AttnRes's `1/RMS(v)` factors only
partially tame, at a cost of `W_h` params (d×d per loop site if full-rank;
25,600 params at proto d160, `FERN-LOOP-SPEC.md:280` — at d1280 full-rank
is 1.64M/site, low-rank `W_h` is a DESIGN choice to make in §d). Dual-bank
buys variable-pass serving (run 10, train 3) at zero training benefit.
Whether anchor+AttnRes+gated-message passes G-flat where anchor alone failed
is exactly Arm D below — unproven until run.

## (d) DECISIVE EXPERIMENT (pre-registered, DESIGN)

**Scale:** shipped 600M-smoke shape (15L, d1280, `train600m_smoke.toml` with
`loop_passes` per arm and window fracs §a.2). IsoFLOP = matched layer
applications/token × tokens. LR schedule defined by *fraction of own run*
(same WSD shape per arm; differing step counts are the isoFLOP consequence,
pre-registered not tuned).

| arm | form | applications/token | tokens (isoFLOP budget) |
|---|---|---|---|
| A | no-loop plain (current shipped config, P1) | 15 | 4000 steps × 8192 = 32.77M |
| B | loop P2 + prelude + AttnRes + gated message | 23 | 2609 steps × 8192 = 21.37M |
| C | loop P3 + same | 31 | 1935 steps × 8192 = 15.85M |
| D | C + FERN anchor injection (§c2.1, scale-invariant, on message/prelude mixing) | 31 | 1935 steps × 8192 = 15.85M (isoFLOP vs C) |
| E (optional) | D + dual-bank KV reuse across passes (GQA layers only, §c2.2) | 31 | same — **NOT_RUN unless harness gains KV interface + step-0 verifier first** (same reason our FERN Arm C was not run, `FERN-LOOP-SPEC.md:307-312`) |

(Applications: A 32.77M×15=491.5M; B 21.37M×23=491.6M; C 15.85M×31=491.4M —
matched within 0.1%, DESIGN arithmetic. Wall per arm ≈ 59 min at the
brief's 9.3k tok/s P1 rate, MEASURED(brief) §e; total ≈ 3 GPU-hours + eval.)

Optional diagnostic arm A′ (P1 + AttnRes, no loop) recommended if GPU time
allows: separates "AttnRes hurts" from "loop hurts", which A/B/C alone confound.

**Pre-registered gates (no retuning; seed 7 as shipped config):**

- **G-pay:** held-out BPB, B ≤ A − 0.02 **and** C ≤ A − 0.02 (loop must pay at
  isoFLOP; 0.02 BPB is the DESIGN threshold from the brief).
- **G-flat:** loop probe (eval passes 1..32 extrapolation on B/C):
  bits(R32) − bits(R3) ≤ +0.02 for the trained-pass arm (same G1 form that
  LOOP-H and FERN-B failed, MEASURED §b).
- **G-supervision:** per-pass CE strictly decreasing across passes at final
  eval (`CE_1 > CE_2 > CE_3` for C), each with counter > 0.
- **G-gate:** learned gate actually moved: `mean|γ|` over loop sites > 0.01
  at end of training (DESIGN threshold), and `loop_fwd` counter =
  steps × (P−1) exactly (missing-report rule: flag on ⇒ counter grew).
  KDA `scan_carry` counter = 0 (§a.4).
- **G-anchor (D vs C, pre-registered delta):** adopt the anchor iff
  BPB(D) ≤ BPB(C) − 0.005 (DESIGN threshold from brief); within ±0.005 = drop
  anchor (extra params/complexity unjustified). Report RMS32/3 ratio and
  depth-flatness d32 for both C and D regardless — the anchor's claimed
  channel is RMS/flatness, so a BPB-neutral but RMS-flat D is recorded as
  evidence, not adoption.
- **Kill:** B and C both fail G-pay ⇒ **loop line closes for our stack**;
  train the plain deep model (arm A form) for the 600M run. No gate/LR
  retuning under this spec. If exactly one of B/C passes G-pay but fails
  G-flat, the line is *not* rescued — flatness is the pre-registered
  adoption condition, per the LOOP-H/FERN precedent.

**External verifier sketch (`verify/loop_prelude_check.py`, DESIGN):**
pure numpy/torch functions over checkpoint + fixed batch ids, no engine imports
under `model/` (state-dict loading only), JSON verdict + exit 0/1/2:
1. **Mixer oracle:** random `vⱼ, q` → numpy `softmax(qᵀv̂ⱼ/√d)` mix vs module
   output; PASS iff maxabs < 1e-5 (fp32). **Gate oracle:** same for
   `κ,γ,x'` formulas (Goodfire appendix, PAPER).
2. **Init identity:** load arm-B weights into twin with P=1 (same AttnRes
   stack, message absent), γ at init (G=0): forward both on fixed batch,
   PASS iff `torch.equal` bitwise and twin `loop_fwd`=0. This is the
   Inkling claim made checkable: *at init the loop model IS the non-loop twin*.
3. **Message-blocked identity:** zero the message input at pass ≥2 → output
   identical to pass-1-only forward.
4. **Counters audit:** read journal/counter dump; PASS iff `loop_fwd`,
   per-pass CE counters, `attnres_msg` all equal expected counts, `γ`
   telemetry present. Any zero ⇒ run void, not a pass.
5. **Pass-curve probe:** evaluate R∈{1,2,3,4,8,16,32} (extrapolation via
   repeated passes, γ gate active) → bits table for G-flat.
6. **QAT exclusion:** assert no `attnres`/`loop` param was ternarized
   (name-based state-dict audit vs `block.py:262-270`).

## (e) 600M first-run prep checklist (regardless of loop decision)

State today (wt-v3 config unless noted):

- [ ] **Data manifest verified.** Config points at
  `train/data-pretrain-bound/train.bin` (train) +
  `train/data-agentic-special/heldout.bin` (heldout)
  (`train600m_smoke.toml:40-41`). ⚠️ Discrepancy to resolve before launch:
  `FIRST600M-SMOKE.md:69-75` used hard15 on `/mnt` (2.0B train / 3.14M heldout
  tokens) and notes `data-pretrain-bound/` heldout was 0 B besides. DESIGN
  check: assert both files nonzero, record exact token counts + sha256 in the
  run manifest; heldout denominator = manifest tokens, never a config guess.
- [ ] **Tokenizer markers probe.** Vocab 32773 = 32768 + 5 added-token ids
  32768..32772 carried by the on-disk corpus (`train600m_smoke.toml:10-11`).
  DESIGN probe: encode/decode each special/marker string, assert ids in
  [32768, 32773) round-trip and appear in a corpus sample at expected rate.
- [ ] **Smoke BPB@200 baseline.** Brief-supplied: 9.47 held-out BPB at 200
  steps, MEASURED(brief) — **not relocated in wt-v3 journals by this audit**
  (grep found no 9.47 row; `FIRST600M-SMOKE.md` records a blocked launch with
  zero steps for the older hard15 config). DESIGN: re-derive from the actual
  `runs/train600m_smoke` journal before using it as any gate denominator;
  until then treat 9.47 as unverified.
- [ ] **Graph/FLA speed.** Brief: 191M graph+FLA 28.1k tok/s @8192;
  600M graph≈eager 9.3k tok/s — MEASURED(brief), not relocated locally.
  Note wt-v3 shipped config has `cuda_graph=false` (capture segfaulted
  2026-12-16 at HEAD cd1ece8, `train600m_smoke.toml:4-7`) — the 600M rate is
  an eager-path number until capture is re-proven. DESIGN: 200-step timing
  drill on the launch card before committing the token budget.
- [ ] **Checkpoint/resume drill.** Trainer resume path exists
  (`train/resume.py`, param-group rebuild `train/checkpoint.py:730-801`).
  DESIGN drill: run 100 steps → kill → resume → assert step count, LR,
  and loss continuity (no step reset, no silent param-group reshuffle).
  Config `ckpt_every=200` (`train600m_smoke.toml:57`) → first real run
  should set a mid-smoke checkpoint to exercise this.
- [ ] **Eval contract.** Shipped smoke: `eval_batches=2, eval_every=1`
  (`train600m_smoke.toml:55-56`) — 2 batches is a tiny held-out denominator;
  BPB noise at that size can exceed the 0.02 gates in §d. DESIGN: fix held-out
  batch ids + byte denominator (`bytes_per_token=3.63578`, :62) in the run
  manifest; report BPB with batch count attached, always.
- [ ] **Projected wall for 2B tokens (DESIGN arithmetic from brief rates):**

  | form | eff. tok/s | 2B tokens |
  |---|---|---|
  | plain P1 @600M (9.3k) | 9,300 | 2e9/9300 = 215,054 s ≈ **59.7 h (2.5 d)** |
  | loop B P2 (×23/15) | 9,300×15/23 ≈ 6,065 | ≈ **91.6 h (3.8 d)** |
  | loop C P3 (×31/15) | 9,300×15/31 ≈ 4,499 | ≈ **123.5 h (5.1 d)** |
  | plain P1 @191M (28.1k) | 28,100 | ≈ **19.8 h** |

  (Assumes tok/s scales inversely with applications; embed/head fixed costs
  make this slightly conservative — stated, not hidden.)

## (f) Risks / unknowns

1. **Vendor claims unreplicated.** Inkling's 1.51–1.91× compute-equivalent gain
   is from internal ladder fits over 3 evaluations at step 2000 (PAPER, their
   numbers, their axes); GLM's ablation is post-SFT benchmark deltas, not
   pretrain BPB (PAPER). Neither is an independent replication. Our §d gates,
   not their percentages, decide.
2. **GLM primary access.** Direct fetch of z.ai/blog/glm-5.4 returned empty in
   this audit; quoted text is from z.ai-domain search extract + docs.z.ai
   mirror. The 26/28/24 partition and 128-token window are figure readings by
   secondary sources (PAPER-2°) — GLM-5.4 config/weights were not published at
   fetch time. Treat GLM numbers as PAPER-with-caveat, never as spec inputs.
3. **AttnRes at our scale unmeasured.** Kimi evidence is 48B/1.4T-token (PAPER);
   nothing locally measures mixer benefit or harm at 191M–650M. Arm A′ (§d)
   exists precisely because AttnRes-vs-loop harm is confounded otherwise.
4. **KDA-across-passes semantics are a DESIGN choice, not established.**
   Reset-per-pass (§a.4) is argued from the init-identity requirement; the
   alternative (carry gist across passes) is untested locally and would break
   bitwise identity. If §d fails, "KDA reset was wrong" is a live hypothesis —
   but re-testing it is a new experiment, not a retune.
5. **Per-pass CE is SILENT in both primaries** (§b). Our §c weights come from
   local MoR-collapse evidence, which is about priced routers. It is possible
   final-only CE + γ=0 init + AttnRes suffices (Inkling may well do exactly
   that); §d pre-registers one ablation direction only if G-supervision fails.
6. **Gate learning speed unknown.** γ=0 init + shared LR may move too slowly
   to matter within 2–3k steps (DESIGN risk). G-gate (§d) detects this
   directly; a fail there closes the line per the kill rule, it does not
   license an LR retune under this spec.
7. **Goodfire mechanisms are correlational.** The d2027 routing coordinate and
   block-3-self-read patterns are observed in a trained 24-layer MoE; nothing
   here assumes they appear in our dense/KDA hybrid. They motivated reader
   placement only.
8. **600M smoke numbers in §e are MEASURED(brief).** BPB@200=9.47 and both
   tok/s rates were supplied in the brief and not relocated in local journals
   during this audit (the older FIRST600M attempt was blocked at launch,
   zero steps). The checklist's re-derivation items are load-bearing: do not
   gate a 2B-token run on brief numbers.

## Sources

PAPER: thinkingmachines.ai/news/inkling-2-mini (fetched full); goodfire.com/
research/interpreting-inkling-2-mini (fetched full incl. appendix);
arXiv:2603.15031 abstract; z.ai/blog/glm-5.4 via search extract + docs.z.ai
mirror (direct fetch empty — §f.2); Raschka GLM-5.4 gallery + llm-stats
(PAPER-2° for partition). Local MEASURED: `wt-v3/src/dormouse_train/model/
{loops,model,block,scan}.py`, `wt-v3/src/dormouse_train/{config,config_validate}.py`,
`wt-v3/configs/train600m_smoke.toml`, `train/research/FERN-LOOP-SPEC.md`,
`RESEARCH50-loops-scale.md`, `RESEARCH50-mor-revival.md`, `FIRST600M-SMOKE.md`.

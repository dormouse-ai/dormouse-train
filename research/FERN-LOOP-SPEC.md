# FERN-Looped-LM vs our loop line: mechanism mapping and one decisive test

**Status: DESIGN spec, read-only. No code changed, no run launched.**
**Subject:** FERN (Fixed-Evidence Recurrent Network), Xu 2026,
<https://github.com/kongtou20070406/FERN-Looped-LM> (README fetched in full
2026-12-15; preprint linked from repo, not endorsed on arXiv yet — PAPER).

Evidence tags, per number: **PAPER** = FERN README claim, not reproduced here;
**MEASURED** = local number with file:line; **DESIGN** = proposed here,
unmeasured. Where a number was supplied in the task brief but not relocated
locally, it is tagged MEASURED(brief) and says so.

## 0. FERN in one paragraph (PAPER)

A weight-tied loop (`Prelude x0 -> Core iterated T times -> Coda`) leaks its
iteration count three ways: explicit step indices/policy parameters
(**Clock 1**), unanchored residual norm/direction drift (**Clock 2**), and a
duplicate-window attention-measure jump when a cached window is re-read
(**Clock 3**). FERN removes all three structurally: a zero-homogeneous anchor
s_t, a measure-balanced dual-bank KV cache, and a hole-free zero-parameter
early exit. Headline (PAPER): 125M matched pretrain (2.0B tok) NLL_T1 3.673 ->
NLL_T4 3.651, Δ_T4->64 = 0.0000, flat to T=32768 (Δ=-0.0003 nats) at constant
21.5 MB BF16 KV vs Ouro 640 GB / Huginn 384 GB at T=32768; 50M algorithmic
depth emergence T_train<=4 -> T_test=16 (+51.6 pp S4 L16, +28.1 pp D4 L16);
mid-loop state swap -42.2 pp exact-match (D4 L12, n=128).

## 1. (a) Mechanism-by-mechanism mapping: FERN -> our loop code

Our loop code lives in two places: production `wt-v3/src/dormouse_train/model/loops.py`
(simplified gate-blended residual loop) and the frozen full arm library
`wt-v3/sandbox/dormouse_sandbox/loops_full.py` + `passes.py` (everything
removed in the variant-1 LOC wave). The LOOP-H production form never ran
(MEASURED: `RESEARCH50-loops-scale.md:312` "Production SS5.2 run remains
unexecuted (needs src LOOP-H)").

### 1.1 Zero-Homogeneous Anchor — MISSING in prod, PARTIAL (different form) in LOOP-H proto

| | FERN (PAPER) | Ours |
|---|---|---|
| Form | `s_t = x_0 + \|x_0\|_rms · W_h · RMSNorm(h_t)` | prod: none. LOOP-H proto: `ζ_t = Q_q(s_{t-1}) + q`, `q=RMSNorm(e)`, `Q_q h = h-(<h,q>/‖q‖²)q` (`tools/loop_h_proto.py:3-6,75`) |
| Invariance claimed | strict ∀α>0: `s(αh_t)=s(h_t)` | OrthoInj fixes component along q (`<ζ,q>=‖q‖²`), not scale of h |
| Anchor object | Prelude output `x_0` re-added every pass, magnitude `\|x_0\|_rms` | q added every pass, but s_{t-1} passes through `Q_q` unnormalised |

Sandbox has a *different* anchor: per-pass learned convex damping
`λ_p=sigmoid(loop_anchor[p]); h=(1-λ_p)h+λ_p·anchor`
(`sandbox/.../loops_full.py:327-331`) — a Clock-1 object (one parameter per
pass), the opposite of FERN's parameter-free-direction anchor. Production
`run_loop` has no anchor argument at all (`wt-v3/src/.../loops.py:137-221`).

### 1.2 Measure-Balanced Dual-Bank KV — MISSING

FERN (PAPER): Bank1 = frozen full-length `(K_E,V_E)` from the Prelude;
Bank2 = in-place window-W live KV overwritten each pass; overlap keys get
logit bias `c=-ln2` so prior weight is 0.5+0.5=1 on the overlap and 1 distantly
(exact step-0 equivalence with a single bank); memory `O(L+W)`, constant in T.

Ours: no KV cache across passes exists to balance. `pass_stream` recomputes
every block on the full sequence each pass (`wt-v3/src/.../loops.py:115-133`);
the scan path can carry KDA recurrent state across passes
(`loops.py:116-129`, `scan_carry` counter) but the loop path passes
`carries=None`. No frozen bank, no live window, no `-ln2` bias, no step-0
equivalence statement anywhere in our code.

### 1.3 Hole-Free Adaptive Depth — MISSING (ours are the opposite shapes)

FERN (PAPER): halted tokens exit Bank2, remain readable in Bank1 (weight
0.5->1), zero learned parameters; hard-token loss 0.0019 vs 0.3072 nats for
hard exit (162x cleaner).

Ours (sandbox, all learned or whole-batch):
- `halt_head`: inference-only break on the *mean* tanh over all tokens
  (`loops_full.py:343-349`) — one scalar per batch, not per-token exit.
- `loop_residual_stop` / `loop_agree_stop`: break on mean relative move /
  mean cosine (`loops_full.py:350-362`) — same whole-batch shape.
- Adaptive gate: break when mean gate score < threshold (`loops_full.py:375-380`).
- Depth cascade (`passes.py:67-150`): the closest analogue and explicitly
  *hole-creating*: easy tokens keep their state, hard tokens are **gathered
  into a compacted subsequence** (`passes.py:75-82,121-129`) so later passes
  read compacted positions, not the full prefix — positions shift, exactly
  what hole-free Bank1 readability exists to prevent.
- MoR quota router (`RESEARCH50-mor-revival.md:121-139`): expert-choice top-k
  with fixed budget; skipped tokens bit-identical to input there, but no
  bank-readability guarantee for later passes' attention.

### 1.4 Clock leaks in our code (file:line) — FERN's audit targets, present in ours

**Clock 1 (explicit pass index):**
- `LoopGates`: one `nn.Linear` per extra pass, indexed by `pass_index`
  (`wt-v3/src/.../loops.py:59,70-81`; sandbox copy `loops_full.py:54,65-76`).
- `pass_stream` threads `pass_index` into `pass_signals.add_index(...)` —
  pass-index embedding added before blocks (`loops_full.py:108-111`), and
  `pass_signals.after(inner, pass_index+1)` after (`loops_full.py:298-302`).
- FiLM per pass: `scale=1+0.1·tanh(pass_scale[p])` (`loops_full.py:242-244`);
  pass-mix weights `pass_mix[p,:len(history)]` (`loops_full.py:238-241`).
- `loop_omega[p]` over-relaxation (`loops_full.py:316-321`); `loop_anchor[p]`
  damping (above); GQA skip `pass_index % every` (`loops_full.py:123`).
- Extrapolation hack admitting the leak: `tools/pass_curve.py:27-57`
  `extend()` repeats the last gate/omega/anchor and extends pass signals to
  evaluate past trained depth.

**Clock 2 (norm/direction drift):** residual write `h=h+β(inner-h)`
(`wt-v3/src/.../loops.py:212`) has no scale anchor; MEASURED consequence:
state RMS 4.4->120.7 over P1->P32 with two-input cos->0.9988
(`LOOP-REALTEXT.md:137-149`). LOOP-H proto bounds this only via OrthoInj
(see 1.1) and still showed RMS P32/P3=1.128 (MEASURED) with BPB conjunct failing.

**Clock 3 (duplicate-window measure):** every extra pass re-runs the same
window blocks over the same positions (`loops.py:115-133`); there is no
softmax-measure correction because there is no cross-pass KV reuse. The
analogue risk in our form is different: pass 2+ re-derives pass-1 attention
rather than reading it, so "no measure jump" is vacuous, not achieved.

### 1.5 What we already have that FERN does not need (context for §2)

- KDA gist: KDA recurrent state is the always-on fixed-size carry
  (`INFINITE-CONTEXT-LSA-MSA2.md:12` "KDA stays the always-on gist (fixed
  state, every token)"); GQA layers are the exact-attention complement.
- Supervision-collapse diagnosis + cure on paper: priced soft halting is
  loss-optimal collapse (`RESEARCH50-mor-revival.md:9-21`); the prescribed
  fix is price-as-quota outside the differentiable path, uniform per-pass CE
  for the backbone (`RESEARCH50-mor-revival.md:151-166`) — unmeasured at
  horizon (MEASURED: exit@1=100% at 300 steps, `ADAPTIVE-LOOP.md:133-147`).

## 2. (b) Which of our measured failures FERN addresses vs rebrands

| Our failure (tag) | FERN mechanism | Verdict |
|---|---|---|
| **G1 FAIL**: bits(R32)-bits(R3)=+0.0358 > 0.02 gate, LOOP-H proto GPU 4500 steps (MEASURED `RESEARCH50-loops-scale.md:308-315`); RMS conjunct passed (1.128<2) | Anchor (Clock 2) + dual-bank (Clock 3) | **Genuinely new test, not guaranteed pass.** LOOP-H already had an anchoring injection (OrthoInj) and passed RMS but failed the BPB conjunct, with two-input rel. distance @P32=0.186 below the [0.2,0.95] band (MEASURED `:305-306`). FERN differs by zero-homogeneity + magnitude from `\|x_0\|_rms`, so it is a different anchor, but the prior local evidence says "anchoring fixes RMS, not the bits slope". Claim Δ_T4->64=0.0000 (PAPER) is exactly the G1 BPB conjunct at 125M/2B tok; at our d160/4500-step scale it is an open measurement (§4). |
| **P32 collapse**: pass curve degrades past trained depth; state RMS inflates, inputs converge (MEASURED `LOOP-REALTEXT.md:119-149`: P32 5.87 BPB, cos 0.9988); pure form saturates to input-independent fixed point by P2 (MEASURED `LOOP-PASS64.md:93-108`: rms_diff 8e-8 @P32); per-pass supervision does not create depth, gain P2->P32 = 0.000000 BPB (MEASURED `LOOP-CLOSED.md:15-17`) | Anchor | **Partially addresses, partially rebrands.** Anchor kills the *scale* channel (PAPER: 0.5x shock Δ=0.0000; `‖h_16‖/‖h_1‖`=1.04 vs Ouro 4.37) and re-injects `x_0` direction every pass (PAPER cos(h4,x0)=0.397 vs 0.02-0.03 Huginn/Ouro). That targets Clock-2 readout. It does **not** by itself prevent directional contraction: `RMSNorm(h_t)` can converge to an input-insensitive *direction* at fixed norm — our LOOP-CLOSED failure is a direction/fixed-point failure (rel. state change 5e-6, `LOOP-CLOSED.md:33-39`), and a norm-idempotent map is the same shape FERN warns about. The brief's "loss .50->.30 between intermediate passes, bounded" (MEASURED(brief), not relocated in local files) is consistent with bounded-but-flat passes, which anchor alone does not fix. Decisive sub-question for §4: two-input divergence @R32, not RMS. |
| **Supervision collapse / exit@1=100%**: priced router exits at pass 1 (MEASURED `ADAPTIVE-LOOP.md:133-147`); learned `loop_loss_weight` 0.5->0.05 floor (MEASURED `SELFHPARAMS-REFUTED.md:21` via `RESEARCH50-mor-revival.md:84-90`); diagnosis: price is loss-optimal before utility forms (MEASURED/DESIGN `RESEARCH50-mor-revival.md:9-21`) | Hole-free zero-parameter exit | **Rebrands the serving half, does not touch the training half.** FERN trains fixed T<=4 (PAPER) and exits at inference with no learned head and no ponder term — so it never enters the price race. But our collapse is a *training-dynamics* race: any ponder-priced or jointly-weighted-CE exit we attach to a FERN backbone collapses the same way (`alive_2≈0` zeroes late-pass CE). Hole-free readability fixes the *cost of exiting* (PAPER hard-token 0.0019 vs 0.3072 nats), not the *incentive to exit*. Our quota fix (`RESEARCH50-mor-revival.md:25-37`) remains orthogonal and still required if we want learned allocation. |
| **KV cost across passes** | Dual-bank | **Mostly irrelevant to our training cost; relevant only to a cached-inference loop we do not have.** Constants (PAPER): FERN 21.5 MB flat vs Ouro 1280 MB @T64. Ours: training recomputes attention per pass (`loops.py:115-133`) — cost is FLOPs, not stored KV, so dual-bank saves nothing in training unless we first build a cross-pass KV cache. Where it could matter: (i) GQA layers in a future cached loop path (Bank1 frozen = the expensive full-L read done once); (ii) KDA layers gain nothing — their state is already O(1) gist, there is no KV bank to freeze. So dual-bank's BPB-relevant content for us is only the Clock-3 measure correction (§1.4), and that only bites once attention actually reuses KV across passes. |
| **Substrate loses to DEEP at isoFLOP**: LOOP +0.188/+0.372 BPB vs DEEP (MEASURED `LOOP-REALTEXT.md:89-93`) | All three | **Not addressed by FERN's own numbers.** PAPER 125M: FERN NLL_T1 3.673 is *worse* than Ouro 3.638 and Dense-2.5B 3.584; FERN's win is flatness + KV + exit, and PAPER itself notes 99% of tokens settle by T=4 on web text (NLL_T1->T4 gain only 0.022). If our binding constraint is isoFLOP BPB vs distinct depth (Gate 0, `RESEARCH50-mor-revival.md:260-263`), FERN offers stability, not superiority. |

## 3. (c) Formalizable invariants + external verifier sketch

Lean statements are candidates (statement = deliverable, proof obligations
named), in the style of `RESEARCH50-loops-scale.md:189-200` and
`RESEARCH50-mor-revival.md:284-315`. The verifier lives **outside** the
engine (`verify/`-style: pure functions over tensors + JSON verdict, no
engine imports), so a pass cannot be manufactured by engine-internal state.

```lean
-- 1. Anchor scale-invariance (eps=0 RMSNorm). NOTE: with eps>0 this is
--    FALSE for small alpha — see §5. Statement must carry the eps hypothesis.
theorem anchor_scale_invariant (Wh : Matrix) (x0 h : Vec) {α : ℝ} (hα : 0 < α) :
    anchor x0 (α • h) = anchor x0 h
-- obligation: RMSNorm (α•h) = RMSNorm h for α>0 (componentwise, eps=0).

-- 2. Step-0 measure equivalence: overlap prior weight restored to 1.
theorem step0_equivalence (l : Fin W → ℝ) :
    softmax (l ++ (l - ln 2)) restricted-to-one-bank = softmax l
-- obligation: exp(-ln 2) = 1/2; duplicated keys each carry weight 1/2,
-- pair sums to the single-bank weight. (Algebra over ℝ, no model hypothesis.)

-- 3. No-hole invariant: every position is readable at every pass.
theorem no_hole (halted : Finset Token) (i : Token) :
    i ∈ halted → i ∈ Bank1.keys
-- obligation: Bank1.keys = univ (frozen full-L), Bank2 exit only removes
-- from Bank2. Structural, by construction of the two banks.

-- 4. (Checker, not a theorem) Clock-probe chance bound:
--    linear probe to classify pass index from h_t must be at chance
--    25% (4-way, PAPER audit) within binomial CI at n=16384.
```

Verifier sketch `verify/fern_clock_audit.py` (DESIGN; inputs = checkpoint +
fixed held-out batch ids; outputs JSON + exit code 0/1/2):
1. **Anchor invariance**: `max‖s(αh)-s(h)‖` for α∈{0.25,0.5,2,4} on random h;
   PASS iff =0 up to fp tolerance *stated in the verdict* (eps caveat §5).
2. **0.5x shock**: ΔNLL under `h1 <- 0.5·h1` mid-loop; PAPER reference 0.0000.
3. **Step-0 equivalence**: dual-bank logits at T=1 vs single-bank reference,
   max abs diff; PASS iff < 1e-5 (fp32) — catches a wrong/missing `-ln2`.
4. **No-hole coverage**: after forcing 30% tokens halted, assert every t<30%
   position appears in Bank1 key set and attention row mass over Bank1 >0.
5. **Clock probes**: linear + 2-layer MLP pass-index probes (5..16), raw and
   unit-normed, shuffled-label control; PASS iff accuracy CI covers chance
   (PAPER FERN 25.1%/25.3% shuf vs Ouro 56.5%/23.8%).
6. **Mid-loop swap (Probe 6 analogue)**: swap/rand/zero h1 between paired
   sequences; report Δaccuracy — the causal-reliance check (PAPER -42.2 pp).
Hard-fail (exit 1) on any of 1-4; probe results reported, gate at §4 numbers.

## 4. (d) ONE cheapest decisive experiment (proto-first)

**Harness to reuse:** `train/tools/loop_h_proto.py` (d160, LOOP-H 2+4+2,
OrthoInj, PLN mean3 cap32, TBPTT b=2, final-only CE;
`tools/loop_h_proto.py:1-27`). MEASURED rate: 4500 steps GPU in 353.2 s
(`RESEARCH50-loops-scale.md:287`); CPU prescreen 600 steps in 1283.9 s under
load (`:246`). Anchor is a one-line recurrence change in `run_recurrences`;
dual-bank applies to the proto's dense attention blocks only (KDA gist
untouched, §2).

**Arms** (same seed 0, same init order, router/gates created last — none here;
4500 steps GPU, threads<=4):

| arm | recurrence | attention across passes |
|---|---|---|
| A ours | OrthoInj `ζ=Q_q(s)+q` (current proto) | full recompute (current) |
| B ours+anchor | FERN `s_t = x_0 + ‖x_0‖_rms·W_h·RMSNorm(h_t)`, W_h zero-init | full recompute |
| C ours+anchor+dualbank | as B | Bank1 frozen `(K_E,V_E)`, Bank2 window W=64 in-place, overlap bias `-ln2` |

Arm C is void unless verifier §3.3 (step-0 equivalence) passes *before*
training. No per-pass CE, no ponder term, no exit head in any arm (final-only
CE as in proto) — supervision collapse is out of scope by design (§2).

**Pre-registered gates** (from `RESEARCH50-loops-scale.md:162-168`, DESIGN
thresholds applied literally to proto bits; seed 0 only = prescreen, not adoption):

- **G1 (primary):** bits(R32)-bits(R3) ≤ **+0.02** AND bits(R8)-bits(R3) ≤
  **+0.01**; RMS ratio R32/R8 < 2; two-input rel. divergence @R32 > 0.10.
  (A is expected to reproduce MEASURED +0.0358 fail — that is the control.)
- **G-clock:** 0.5x shock Δbits < 0.001; pass-index probe (5..16) accuracy
  within chance CI (25% ± binomial at probe n).
- **G2-guard:** bits(R3) of B/C not worse than A by >0.02 (anchor must not
  buy flatness by lobotomising the trained depth).

**Kill criteria (pre-registered, no retuning):**
- B fails G1 BPB conjunct (bits(R32)-bits(R3) > 0.02) → FERN anchor is a
  rebrand of OrthoInj at our scale; **stop the FERN line**, keep scan
  (same instruction as the original G1 verdict, `:311-313`).
- B passes G1 but two-input divergence @R32 ≤ 0.10 → anchor fixes norm, not
  contraction (§2 row 2); stop, record as Clock-2-only fix.
- B passes, C ≤ B on G1/G2 → dual-bank adds nothing without a cached
  inference path; do not build one on this evidence.
- Any integrity counter at 0 (anchor-applied count, TBPTT smoke grad,
  dual-bank Bank2-write count in C) → run void, not a pass.

Cost (DESIGN): 3 arms × ~6 min GPU train (MEASURED rate) + eval/probe
~2 min/arm ≈ **25 GPU-min total**. CPU fallback exists but is ~20x slower;
run GPU prescreen only, production-form run stays gated on G1+G2 as before.

## 5. (e) Honest unknowns

1. **PE confound (PAPER, flagged in their own README):** 125M FERN Core uses
   `hybrid_damped_rope` (ALiBi+RoPE) while Dense/Ouro/Huginn baselines use
   bare RoPE; their updated clarification states an independent 50M
   replication found the long-context margin (L=8192/32768) comes primarily
   from ALiBi, while zero-drift depth flatness (Δ_T4->256=-0.0001) and
   constant KV hold with bare RoPE. The matched 6-arm PE matrix is promised,
   not published. Do not quote L=32768 NLL 3.685 as a loop result.
2. **Strict zero-homogeneity needs eps=0.** With `RMSNorm(h)=h/√(mean h²+ε)`,
   α-invariance is only approximate and fails for small α. PAPER claims
   "strictly invariant ∀α>0"; the eps handling in released code was not
   audited here (UNKNOWN).
3. **Flatness is not unique to FERN in their own table:** Huginn-125M shows
   Δ_T4->64=-0.0002 and chance clock probes (PAPER audit table). FERN's
   distinct claims are the *bundle* (anchor + constant KV + hole-free exit),
   not flatness alone. Ouro is the collapsing comparator.
4. **Single-seed / CI gaps (PAPER):** only the Bank2-drop intervention carries
   a 95% CI (+0.01639 [+0.01297,+0.01981]); seed counts for the 125M table
   are not stated in the README. The -42.2 pp swap result is one cell
   (D4, L12, n=128). T=32768 flatness (Δ=-0.0003) is an eval on a checkpoint
   trained T<=4 — extrapolation stability, not trained-depth quality.
5. **Not reproduced here:** no FERN code was run; `tests/test_fern_invariants.py`
   in their repo is their own suite. x0 in the anchor is the Prelude output
   *inside* a 2-layer prelude — whether `x_0` there means embedding or
   prelude output affects the `‖x_0‖_rms` magnitude channel (UNKNOWN from
   README alone; §4 arm B fixes it as prelude output, DESIGN choice).
6. **Local unknowns carried, not resolved:** the brief's P32 "loss .50->.30"
   figure was not relocated in local files (nearest MEASURED analogues cited
   in §2); LOOP-REALTEXT journal-vs-ckpt gap (+0.188 vs +0.372 BPB,
   `LOOP-REALTEXT.md:95-103`) is unresolved and would contaminate any
   production-form G2; MoR quota remains CODE+TESTS, no training measurement
   (`RESEARCH50-mor-revival.md:359-361`).

## 6. Sources

FERN README (fetched full, 2026-12-15) — Architecture, Headline Results,
three-clock audit, PE clarification. Local: `RESEARCH50-loops-scale.md`
(LOOP-H spec, G1 gates, proto verdicts), `LOOP-REALTEXT.md`, `LOOP-CLOSED.md`,
`LOOP-PASS64.md`, `PASS-IDENTITY-SUMMARY.md`, `ADAPTIVE-LOOP.md`,
`RESEARCH50-mor-revival.md`, `tools/loop_h_proto.py`, `tools/pass_curve.py`,
`wt-v3/src/dormouse_train/model/loops.py`,
`wt-v3/sandbox/dormouse_sandbox/{loops_full,passes}.py`.

## 7. Results: §4 arms A/B run (MEASURED, 2026-12-15)

Proto only (`train/tools/loop_h_proto.py --fern-anchor`; no `src/` edits).
Arm B form: `zeta_t = x0 + rms(x0)*Wh*RMSNorm_bare(h_{t-1})`, `x0=e`
(prelude output), `h_0=0`, `Wh` zero-init Linear (created after head, so
common init/RNG matches A; +25,600 params). RMSNorm eps=1e-5. Arms A/B:
4500 steps, seed 0, batch 64, threads 2, GPU0 RTX 5070 Ti pinned
(`CUDA_VISIBLE_DEVICES=0`; foreign use 1215 MiB < 2 GiB). Artifacts:
`train/runs/fern_loop/{armA,armB}.json` + `.log` + ckpts every 500.
Smoke first (CPU, 5 steps, both finite; anchor invariance on untrained
model was vacuous, re-measured after training below).

| arm | bits R3 | bits R8 | bits R32 | d8 | d32 | RMS32/3 | div@32 | final loss | wall |
|---|---|---|---|---|---|---|---|---|---|
| A OrthoInj | 4.5664 | 4.5491 | 4.6022 | -0.0173 | +0.0359 | 1.128 | 0.186 | 3.0229 | 140.9s |
| B +anchor | 2.8554 | 2.8837 | 2.8836 | +0.0283 | +0.0283 | 1.001 | 0.816 | 1.1016 | 134.9s |

A reproduces the prior MEASURED +0.0358 fail. B pass curve: P1 3.0726,
P2 2.9052, P3 2.8554, P4 2.8912, P8/P16/P32 2.8837/2.8837/2.8836 (flat
after R8, but the R3->R8 step is the fail). `Wh` learned (norm 11.22,
maxabs 0.566); anchor_applied=13,990; TBPTT smoke pass both arms; no NaN.
Scale-invariance after training (maxabs dev, alpha 0.25/0.5/2/4):
8.8e-05 / 3.1e-05 / 1.5e-05 / 1.5e-05 — eps-level, as §5.2 predicts.

**G1 verdict: B FAIL** (bits(R32)-bits(R3)=+0.0283 > 0.02 and
bits(R8)-bits(R3)=+0.0283 > 0.01; RMS and divergence conjuncts pass).
G2-guard passes trivially (B R3 bits better than A by 1.71). Per the
pre-registered kill rule (§4): the FERN-anchor line closes as a rebrand
of OrthoInj *for the G1 flatness gate at this scale*, despite the large
absolute/bits and final-loss improvement — that improvement does not
rescue the gate and no retuning is ran.

**Arm C NOT RUN.** `LoopBlock` (`tools/loop_inject_proto.py:283-301`)
has no KV-cache interface; a faithful dual-bank needs per-tied-block
Bank1/Bank2 plumbing, ALiBi bias split across banks, and the §3.3
step-0 equivalence verifier before training (§4 voids C without it).
Sequence length here is <=9 tokens << W=64, so window eviction would be
degenerate anyway. Not faked.

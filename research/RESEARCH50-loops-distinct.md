# RESEARCH50: revive loops via per-pass distinct functions — spec sheet

Status: **spec, not a result.** No code run for this document. Source
measurements: `LOOPS-BEAT-DEPTH.md` (L1/L2/L3 arms, 1500 steps, seeds 0,1),
`LOOPS-EQ-DEPTH.md`, `LOOP-INJECT.md` iter3/iter6, `PASS-IDENTITY-CLOSED.md`,
`LOOPS-MATH.md`, `LOOPS-LITERATURE.md`. Prototype to extend:
`tools/loops_beat_depth_proto.py` (CPU, threads=4, no production code).

## 1. Honest read of our measurements first

`LOOPS-BEAT-DEPTH` run (train chain depths 1..3, fixed 8 passes, per-pass CE,
d=160, n=500/depth, chance .0156, 1500 steps, 2 seeds; absolute levels
undertrained vs the 4000-step iter3 row, within-run arm differences only):

| arm | params | d2 mean | d3 mean | d6 (unseen) | d8 (unseen) |
|---|---|---|---|---|---|
| B0 (shared, reference) | 332,544 | .343 | .137 | .041 | .034 |
| L1 (FFN adapters r8 + pass emb) | 436,224 | .365 | .160 | .031 | .026 |
| L2 (tape) | 363,552 | **.415** | .157 | .044 | .033 |
| L3 (L1+L2) | 467,232 | .404 | .160 | .044 | .024 |
| DEEP8 (8 distinct blocks) | 2,493,024 | .314 | .141 | .037 | .025 |

- Seen depths: tape is the carrier (L2 vs B0 at d2: +9.2 pts seed 0, +5.2 pts
  seed 1, mean +7.2 pts; d3 +2.0 pts). Adapters alone are weak (+2.2 pts d2
  mean). L3 does not stack on L2 (.404 vs .415 d2, worse d8).
- Unseen depths: **generalization is 0 for every arm**, loops and DEEP8 alike
  (all .024–.044 vs chance .0156; margins vs DEEP8 ≤ +0.8 pt, sign flips across
  seeds). Pass curves at d6/d8 are flat in .015–.042 from pass 1; P=16
  extrapolation gains nothing. The beats-depth gate (≥ +3 pts at d6 AND d8,
  seed-consistent) failed for L2 and L3.
- Cross-checks close the escape routes: `LOOPS-EQ-DEPTH.md` (1200 steps) found
  LOOP-B ties DEEP-8 on seen depths at equal applications and loses to
  matched-params DEEP-WIDE by 10.0 pts at d2; `LOOP-INJECT.md` iter6 (20000
  steps) saturates seen depths (.998/.916) while d6 stays flat at .060 —
  more steps do not buy depth generalization. `PASS-IDENTITY-CLOSED.md`
  (real text): post-block FiLM and rank-4 adapter were absorbed by the
  residual blend + final RMSNorm (zeroing them cost 0.00015 / 0.00002 BPB);
  only the pre-block pass-number embedding survived (−0.012 BPB, signal used).

Conclusion the spec must respect: at this scale **weight sharing is not the
binding constraint on unseen-depth generalization** — DEEP8, the
maximally-distinct upper bound, also fails at d6/d8. adapters+tape buy
seen-depth learning, not extrapolation, in the forms already tested.

## 2. Why the shared loop collapses (the thing the design must break)

Autonomous iteration `h ← F(h; x)` with `F` contractive in `h` has one
fixed point `h*(x)`; the pass-to-pass delta decays like ρ^p (ρ = spectral
radius of the Jacobian) and extra passes recompute the same state. Measured
signatures: pure form Δh at pass 3 ≈ 5e-6, residual form inter-pass cosine
0.99+, production form pass3−pass2 delta 7.1e-8 with BPB flat from pass 2
(`LOOPS-MATH.md`, `PASSES-USEFUL.md`). With identical weights and identical
input each pass, idempotence is the optimal strategy — the model cannot do
otherwise. Two proven aggravators must stay off: a spectral cap (removing it
raised retained distance ×1.75, `LOOP-INJECT.md` iter1) and post-LN every
pass (B-fixed6 d2 .115 with LN vs .773 without, iter3); the skip-free pure
form is dead in every variant tried and is not revived here.

Breaking the collapse requires the map to be **non-autonomous**: pass p must
apply a genuinely different function `F_p`, and/or read state beyond `h_{p-1}`
(tape), so there is no single fixed point to converge to and `F_p ∘ … ∘ F_1`
can progress like a stack of distinct layers. A scalar ω only rescales the
transient of the same map (same fixed point) — tested, hurts (iter3). A
pass embedding alone tells the model which pass it is but gives it almost
nothing pass-specific to compute with.

## 3. Design: DISTINCT-v2 (spec)

Base form (unchanged winner): residual pre-norm block, `h_0 = 0`,
`h_p = Block_p(h_{p-1} + x + e_p)`, **no post-LN, no spectral cap**, per-pass
CE averaged over all 8 passes, fixed P=8 train and test (sampled-pass regimes
were cleared as harmful: CAP8 ≪ fixed-6 on seen depths, sampled-to-32
destroyed learning, `LOOP-INJECT.md` iter5/5b).

Two additions on top of B0, both zero-init so init is bit-identical to B0
(self-check `max|Δlogit| = 0.0` required before training, as in L1/L2/L3):

**(a) Per-pass LoRA on all four linears inside the block — not FFN-only,
not post-block.** For pass p and each shared weight `W ∈ {W_qkv, W_out,
W_up, W_down}`: `W_p = W + B_p A_p`, `A_p: d_in→r`, `B_p: r→d_out`, `B_p`
zero-init, no biases, independent tables per linear per pass. r=16.
Placement is the fix vs the failed forms: inside the block, on the attention
path as well as FFN, additive in weight space — it cannot be absorbed by a
final norm the way post-block FiLM was (`PASS-IDENTITY-CLOSED.md`), and it
changes the direction of computation, not just scale/shift. L1's FFN-only
r8 inside-block adapters gave only +2 pts seen; v2 tests whether that was
rank/placement weakness or whether distinctness itself is inert here.

**(b) Tape between passes, verbatim L2 form (the proven +9.2/+5.2 pt arm).**
After pass p (0-indexed): `c_p = W_w · masked_mean_pool(block_out_p)`,
`c_p ∈ R^64`. Before pass p+1, read strictly previous cells by cosine
content attention, fixed τ=0.1: `q = W_q pool_p`, `α_j = softmax_j(cos(q,
c_j)/τ)`, `r = Σ α_j c_j`, `h ← block_out_p + W_o r` broadcast over tokens,
`W_o` zero-init. Tape makes the augmented state history-dependent: even if
`h` alone converged, the read term differs per pass because the tape grows.

Deliberately unchanged from L2/L3: tape (pooled, global broadcast, τ fixed,
strictly-previous read) and pass embedding `e_p` (8 trained rows, zero-init,
index clamped to 7 beyond P=8). Per-token tape and include-self read are
named variants for later, not smuggled into the decisive run — one change
(adapter placement+rank) at a time, tape kept as the proven carrier.

### Params and FLOPs (proto scale d=160, d_ff=640, P=8; exact counts)

Per-pass LoRA r16, all linears: qkv 16·(160+480)=10,240; out 16·(160+160)=
5,120; FFN up+down 2·16·(160+640)=25,600; total 40,960/pass. Adapters have
no biases (matching existing `Adapter`, `tools/loops_beat_depth_proto.py:122`).

| arm | params | vs DEEP8 | FLOPs proxy/example @d6, P8 |
|---|---|---|---|
| B0 | 332,544 | 13% | 73,728,000 |
| L2 (tape only, ablation rerun) | 363,552 | 15% | 74,219,520 |
| DISTINCT-noTape (adapters v2 only) | 661,504 | 27% | 83,558,400 |
| **DISTINCT-v2 (a+b)** | **692,512** | **28%** | **≈84,049,920** |
| DEEP8 | 2,493,024 | 100% | 73,728,000 |

DISTINCT-v2 = 332,544 + 8·40,960 adapters + 1,280 pass emb + 31,008 tape
(params exact; FLOPs proxy = `2·seq·passes·(307,200+40,960)` + tape
≈ +14.0% vs B0/DEEP8 at equal applications). The claim under test is
therefore a **storage claim** (28% of DEEP8 params), not an iso-FLOP claim;
the +14% FLOPs handicap is disclosed, and DEEP8 remains the gate baseline.

## 4. Primaries (adapter / modulated shared blocks)

| source | mechanism borrowed | published evidence | mismatch at our scale |
|---|---|---|---|
| Dehghani et al. 2019, Universal Transformer §2.1 Eq. 4-7 | fixed time embedding P^t added every step: the shared step knows its index | LAMBADA ppl 142 (ACT) vs 7321 for 6-layer Transformer at equal params | 6–9 steps/token, equal-params not equal-FLOP |
| Lan et al. 2020, ALBERT §3.1 | cross-layer parameter sharing as the null hypothesis | 12M vs 108M params at same depth, near-parity dev scores | parameter savings only; no quality claim vs depth |
| Geiping et al. 2025, Huginn §3.1–3.3 (arXiv:2502.05171) | input injection every recurrence + adapter A:[s;e]→h; randomised depth, TBPTT last k=8 | reasoning gains grow to r=32/64; bad run Fig. 5: identical PPL at 1 and 32 recurrences when the state is ignored | 3.5B params, ~800B tokens ≈ 4·10⁵× our 4000-step token count |
| Zhu et al. 2026, Ouro §3.2–3.3 (arXiv:2510.25741) | per-loop LM heads + exit gates + entropy-regularised depth objective | 1.4B/4 loops ≈ 4B dense on most benchmarks | per-loop specialization at the head, not the trunk; 7.7T tokens |
| Bae et al. 2025, Relaxed Recursive §2.3 Eq. 3, Tab. G.2 | **layer-wise LoRA per loop iteration** — closest primary to (a) | 2-loop Gemma, Avg init: strict tying 46.7 → rank-512 LoRA 55.5 → full 60.1 few-shot avg | rank 512 on a ~1B model; LoRA recovers much, not all, of the tying gap |
| Hu et al. 2021, LoRA (arXiv:2106.09685); Houlsby et al. 2019, adapters (arXiv:1902.00751) | low-rank ΔW = BA algebra; bottleneck adapter algebra | established PEFT forms | trained as transfer adapters, not per-pass loop specialization |
| Perez et al. 2018, FiLM (arXiv:1709.07871) | per-condition scale/shift modulation | conditioning standard | our own post-block FiLM was absorbed (0.00015 BPB); v2 uses in-weight LoRA instead |
| Bai et al. 2019, DEQ §3.1; Huang et al. 2026, Looped Done Right II Tab. 18 | fixed-point framing; input injection necessity | without injection PPL at R=64 is 9349 vs 22.71 with it | — |
| Schwethelm et al. 2026, iso-depth scaling law §6 | **counter-evidence**: one recurrence ≈ φ=0.46 of a unique block at fixed FLOP | looped models trail non-looped at matched FLOP | sets the prior: expect parity at best, not a win |

## 5. Decisive experiment — gate unchanged

Primary run (the only run that can pass): arms B0, DEEP8, L2, DISTINCT-noTape,
DISTINCT-v2. 4000 steps, seeds 0,1,2, batch 64, AdamW lr 3e-3 wd 0 cosine
to 0.1×, clip 1.0, fixed P=8, per-pass CE, train chain depths 1..3, eval
n=500/depth on `Random(777000+depth)` at depths 2/3/6/8 (chance .0156),
threads=4, identical data stream across arms. Plus: pass curves 1..8,16 at
d6/d8, P=16 extrapolation (reported, not gated), and two ablations at eval
(zero adapters+e_p; zero tape read) on the trained DISTINCT-v2.

```
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/loops_beat_depth_proto.py \
  --steps 4000 --seeds 0,1,2 --batch 64 --lr 3e-3 --eval-n 500 \
  --arms B0,DEEP8,L2,DISTINCT-NOTAPE,DISTINCT --adapter-rank 16 --threads 4 \
  --out research/loops-distinct-results.json
```

**Gate (verbatim from `LOOPS-BEAT-DEPTH.md:121-122`, unchanged):**
DISTINCT-v2 > DEEP8 at depth 6 AND depth 8 by ≥ 3 pts mean, seeds consistent
(no sign flip). Seen-depth wins explicitly do **not** pass this gate — that
is the L1/L2/L3 result already on record. Two mechanical pre-checks must
also hold or the run is declared inert regardless of accuracy: (i) eval-time
zeroing of adapters+e_p drops d2 accuracy ≥ 2 pts and zeroing tape read
drops d2 ≥ 2 pts (signal used, cf. FiLM 0.00015 BPB absorption); (ii)
relative state delta ‖h_p − h_{p−1}‖/‖h_p‖ at passes 3..8 stays > 1e-3 and
does not decay to < 1e-4 (vs pure-form 5e-6). Fail on the gate = the
distinct-loop claim is buried at proto scale; do not retry with a moved gate.

Prior expectation, stated before running: **fail.** DEEP8 is the expressivity
upper bound for per-pass distinct functions and it sits at chance on d6/d8;
r16-LoRA distinctness (28% of DEEP8 params) plus the L2 tape already measured
+0.7 pt at d6 with a seed sign flip. The run's value is decisive falsification
of the strongest cheap form, and clean attribution (noTape / L2 arms) if any
component surprises.

Conditional diagnostic (runs only after a gate failure, does not move the
gate): same DISTINCT-v2 spec, train depths 1..6, test depth 8 — the
curriculum arm `LOOPS-BEAT-DEPTH.md:150-156` named but never ran. If v2 wins
there while DEEP8 does not, the binding constraint is the training-depth
distribution, and any claim is narrowed to curriculum-dependent. If it also
fails, distinctness+tape is dead at this scale in both regimes.

If the gate passes: next step is not adoption — it is the real-text arbiter
already named in `LOOP-INJECT.md` iter6 (B-none+distinct A/B vs deeper
non-looped twin, isoFLOP, pass curve to P=32). If it fails: production stays
fixed-6 B-none (or 2 passes; 6 passes = 3× work for +0.000 BPB,
`LOOPS-MATH.md`) plus the cheap pass-embedding trick (−0.012 BPB).

## 6. Implementation checklist (minimal diff, proto only)

- `tools/loops_beat_depth_proto.py`: generalize `Adapter` to all-linear
  per-pass LoRA (qkv/out/up/down tables, r from `--adapter-rank`, B zero-init,
  bias=False); add arms `DISTINCT`, `DISTINCT-NOTAPE`; keep L1/L2/L3 arms and
  tape code untouched; extend init self-check to DISTINCT arms (must print 0.0).
- Smoke: 5-step all-arms run (shapes, param counts vs §3 table, self-check),
  then 150-step timing. No production `src/` edits, no commit by the executor.
- Report: per-seed table at d2/d3/d6/d8, pass curves, P16, ablation drops,
  state-delta series, exact command and wall. Noise scale: SE ≈0.9 pt at
  p=.04, ≈2.2 pts at p=.4 (n=500); margins <2 pts/seed are noise — the ≥3 pt
  gate with seed consistency is sized to that.

Limitations inherited and stated: proto scale only (d=160, synthetic chains);
conclusions do not transfer to pretrain scale (Huginn/Ouro token counts are
10⁵–10⁶× ours) in either direction. Rank 16 all-linear and tape+adapter in
this exact form are untested — that is what the decisive run is for.

# RESEARCH50 — Recurrent loops at scale: why ours saturate at P=2, and the one run that decides

Date: 2026-12-13. Role: researcher R01, literature + internal evidence only. No code edits, no runs.
Internal sources read in full: `TECHNOLOGIES.md`, `LOOP-FINAL.md`, `LOOP-CLOSED.md`,
`LOOPS-TRUTH.md`, `LOOPS-DEPTH.md`, `LOOPS-MATH.md`, `LOOPS-MEANINGFUL.md`, `LOOPS-LITERATURE.md`,
`LOOPS-BEAT-DEPTH.md`, `LOOPS-EQ-DEPTH.md`, `LOOP-INJECT.md` (iters 1-6), `LOOP-DEQ.md`,
`LOOP-PASS64.md`, `LOOP-REALTEXT.md`, `LOOP-GRAPH-AUDIT.md` (all in this directory).

---

## 1. Bold thesis

**Our loop does not fail because recurrence is weak. It fails because it is trained as a
fixed-depth function approximator, not as a fixed-point solver.** Every internal arm combined
at most one ingredient of the recipe the literature converged on between Huginn (2025),
Parcae and *Looped Models Done Right* I/II (2026):

- loop a **middle core** between untied prelude and coda (not whole-stack replacement),
- re-inject the prelude output **every** recurrence, with the component parallel to the
  injection removed (orthogonal injection) and the injection spectrally constrained,
- **sample the depth** during training (per sequence in Parcae's correction) so the map must
  work at many depths from many starting states,
- **truncate BPTT to the last b recurrences** (b=2 in Part II fixed-depth, b=8 Huginn),
  which shapes a path-independent fixed point,
- supervise **only the final state** (Huginn) or weight per-loop losses by a learned exit
  distribution with entropy (Ouro) — never the same target uniformly at every pass.

We did the opposite bundle: fixed P (2, 6, or 16), full BPTT, the same next-token target at
every pass (or no per-pass signal at all), state replacement `h <- norm(Block(h))` or
unnormalised residual accumulation, and an anchor term measured at 0.35% of the state signal.
The two failure modes we measured are exactly the two failure modes that bundle predicts:
the pure form collapses to an input-independent fixed point by pass 2, and the residual form
explodes/drifts past the trained depth. DEQ got the stability half (bounded, rho=0.983,
input-dependent at P=128) with chance accuracy; B-none got the computation half on seen
depths with no stability past P=6. Nobody has run the conjunction.

**Falsifiable claim:** the conjunction form (spec in §5), trained once at the LOOP-REALTEXT
scale (~35 min GPU, §4), will (a) stay within 0.03 BPB of the isoFLOP distinct-layer baseline
at its mean trained depth, and (b) not degrade by more than 0.02 BPB out to R=32, with bounded
state norm. If it fails either, loop-for-BPB is dead in this codebase at affordable scale —
not "needs more tuning" — and depth budget goes to distinct layers, hyperconnections, and
the already-measured scan. If it passes, it is the first loop form here with a test-time
compute axis, which no previous arm has shown.

Scale honesty: Huginn trained 800B tokens, Ouro 7.7T, Part II 21.5B-343.6B. Our longest
real-text loop run is 49M tokens (LOOP-REALTEXT), 4-5 orders below. Our 5x-step synthetic
LONG run saturated seen depths (d2 .998) with d6 flat at .060, so "just train the current
form longer" is already refuted on the harness where it was tested. The claim above is
therefore about form, tested at medium scale, not about scale emergence.

## 2. Our measured loop baseline (the numbers the thesis must beat)

| Evidence | Form / protocol | Result |
|---|---|---|
| `LOOP-PASS64.md` p1 ckpt | pure+norm, trained P=6, 3 blocks d768, step 3000 | BPB 3.79585@P1, **2.76517@P2..P64 identical**; two-window rms_diff 8.1e-8@P8, cos=1.0. State is the same vector for every input from P2. |
| `LOOP-FINAL.md` D0/D1/D2 | 3 blocks, 1000 steps, trained to P=16 in D2 | All arms saturate at P=2 (D2: 3.3124@1 -> 2.7324@2..16). Even a model trained on 16 passes gains nothing past 2. |
| `LOOP-CLOSED.md` P0/P1/P2 | 3 blocks, 6 passes, 3000 steps, only `loop_loss_weight` varies | Gain P2->P32 = **0.000000 BPB in every arm**. Per-pass CE spread over passes 2-6 is 0.0010-0.0031; relative state change at pass 3 is 5.4e-6 (best arm). Per-pass supervision improved the fixed point (CE 8.20->7.45) and made P2 mandatory (P1 worse by 1.19 BPB), but created no depth. |
| `LOOP-REALTEXT.md` (production form) | residual+anchor+gate+per-pass CE 0.5, real text, **isoFLOP**: 6 distinct x2 passes vs 12 distinct x1, 6000 steps x 8192 tok, seed 7 | LOOP BPB **1.7531 journal / 1.9378 ckpt-rescore** vs DEEP **1.5655**. Gap +0.188/+0.372, outside the +0.03 rejection band. Pass curve degrades immediately: P4 3.12, P8 4.51, P32 5.87 BPB. State RMS 4.4@P1 -> 120.7@P32 while two-window cos -> 0.9988 (input-insensitive drift, not collapse). Verdict there: REJECTED for pretrain. |
| `LOOP-INJECT.md` iters 3-6 (proto) | B-none = residual+injection, no post-LN, fixed-6 | Seen depths strong (d2 .773, d3 .377, 3-seed means) but d6 .047/d8 .033 at chance. LONG 20000 steps: d2 .998, d3 .916, **d6 max .084, final .060** — no emergence. Sampled-to-32 training destroys learning (norm explosion, loss stuck ~4.4); CAP8 log-uniform recovers only d2 .336; TBPTT neutral there; fixed damping beta=0.05 harmful. Post-LN is the dominant negative on B (.773->.115). |
| `LOOP-DEQ.md` D1 | damped convex blend + spectral cap <=1.0 + log-uniform P1..16 | Stability PASS (RMS ratio P128/P8 = 1.12, tail rho=0.983/pass, two-input rel. dist .806@P128) but accuracy at chance at every P (d3 .032-.040). Stable but useless. |
| `TECHNOLOGIES.md` §1, §4 | early curve + scan | The widely quoted CE curve 5.2319/5.0165/4.8815/4.8424@1/2/4/8 (-7.44%) is **unverified**: `LOOP-GRAPH-AUDIT.md` found no journal/checkpoint artifact and a screening retrain was flat (7.9715->7.9659). Do not cite it as a baseline. At equal FLOPs, 96 distinct layers beat 12x8 passes (1.487 vs 1.507 BPB). Scan (pass per slice, state carried) is the one parity result: BPB 1.663 vs 1.647 one-pass, 32,150 tok/s (2.6x the 12-pass loop), carry probe +0.576 vs +5.296 (control) on slice corruption. |

Reading of the table: the production residual form is **worse than distinct depth by
0.19-0.37 BPB at equal FLOPs and has no usable pass axis** (degrades past trained P=2).
The pure form has a pass axis of length exactly 1 extra pass. Any new loop claim must be
measured against LOOP-REALTEXT's DEEP=1.5655 and the P32-degradation criterion, from a
freshly rescored checkpoint (the journal-vs-ckpt gap there, 1.75 vs 1.94, is itself a
checker lesson: in-process loop eval state does not reproduce from ckpt).

## 3. Literature (primary sources; visit status honest)

VISITED = abstract/method/results text returned this session via websearch/fetch of the
arXiv HTML/PDF. UNVISITED = carried from `LOOPS-LITERATURE.md`, not re-verified this session.

| Source | Mechanism that matters | Published result | Limit / caveat | Status |
|---|---|---|---|---|
| Huginn, Geiping et al. 2025, arXiv:2502.05171, https://arxiv.org/abs/2502.05171 | Prelude P (2L) -> core R (4L) looped: `s_i=R(e,s_{i-1})`, e=P(x) **concatenated+adapter-injected every step**, s0 random; coda C (2L). Sandwich RMSNorm. r sampled per sequence from log-normal Poisson (mean 33, median 29); **TBPTT through last k=8 only**; loss at coda only, **no per-pass loss**. 3.5B, ~800B tokens. | Test-time recurrence improves reasoning: ARC-E 49.1@r4 -> 69.9@r32; GSM8K ~0 -> 42.1 (CoT-scored). Beats its 1-pass twin at matched tokens on hard tasks. | No held-out LM-loss vs deeper model at equal FLOP. Gains are reasoning/test-time compute. Paper's own bad run: val PPL identical at r=1 and r=32 because the model learned to ignore the state (via LOOPS-LITERATURE; Fig.5 not re-verified here). | VISITED (abstract, §3 excerpts) |
| Ouro / LoopLM, Zhu et al. 2025, arXiv:2510.25741, https://arxiv.org/abs/2510.25741 | Whole stack looped R=4; **per-loop LM head + exit gate** λt(x); loss = Σ pφ(t)·L(t) − β·H(pφ) (uniform-prior entropy); stage-2 trains gate only on realised per-step loss improvement (k=50, γ=0.005); Q-exit at inference. 1.4B/2.6B, 7.7T tokens. | Matches dense models up to ~4-12B on benchmarks (e.g. GSM8K 78.9 vs 72.9 for a larger dense); advantage attributed to knowledge *manipulation*, not storage (~2 bits/param either way). | Next-token loss not guaranteed to decrease per loop (its appendix, via LOOPS-LITERATURE). IsoFLOP evidence is synthetic QA, not LM loss. States do not converge (Part II §1 via LOOPS-LITERATURE). | VISITED (abstract, §3.2-3.4 excerpts) |
| Done Right I, Huang et al. 2026, arXiv:2610.23036, https://arxiv.org/abs/2610.23036 | Matched 730M stored / 112 logical layers: Ouro-style (28 tied x4) vs Huginn-style (P8 + R12x8 + C8). Isolates envelope, injection, state-init. | Huginn-style beats Ouro on **10/10** dense benchmarks at 730M/336B tokens. vs 112-layer feedforward MoE at matched logical compute: wins DROP/GSM8K, ties MATH500, loses 7. Input injection mainly helps retrieval/context; random init and H/L states mixed-to-negative. | Win is over Ouro and narrow vs feedforward; no LM-loss-beats-depth claim. | VISITED (abstract + §3 excerpts) |
| Done Right II, Huang et al. 2026, arXiv:2610.06833, https://arxiv.org/abs/2610.06833 | Fixed-point shaping: **learned depth prior** (prediction feedback + entropy λH + budget term, mean-depth matched) replacing fixed PLN; **orthogonal injection** `ζ = Qq Λh + q`, `Qq h = h − <h,q>q/\|\|q\|\|²`; TBPTT last b. 100M-1.6B. | Learned prior lowers val PPL 0.7-1.8% at same mean depth (≤1.6% more FLOPs); OrthoInj lowers PPL 0.3-1.4% vs Parcae injection at every scale. Fixed R=5 full BPTT: extrapolating to R=64 raises PPL >25%, terminal-KV sharing +21%; **TBPTT b=2: ≤2-3%**. Without injection PPL R5 39.85 -> R64 9349 (Tab.18 excerpt). At 1.6B learned-prior + 3x smaller KV matches fixed-depth full-cache downstream avg. | Gains are vs other looped recipes, ~1% PPL scale — not vs distinct depth. Entropy term is load-bearing (removing it: GSM8K 47.92->36.47 at 1.6B, via search excerpt). | VISITED (abstract, §1/§4/Tab.18 excerpts) |
| Parcae, Prairie et al. 2026, arXiv:2604.12946, https://arxiv.org/abs/2604.12946 | Loop as dynamical system `h' = A h + B e + R(h,e)`; instability traced to **spectral norm of injection A**; constrain A via discretized negative-diagonal; RMSNorm on e (added after a late explosion ~150k steps at 1.3B); **per-sequence depth sampling correction** (sample T, forward T−b no-grad, backprop last b) to cut loss spikes vs lockstep sampling. | Up to 6.3% lower val PPL than prior large looped models; at 1.3B +2.99 CORE / +1.18 Core-Extended vs strong Transformer at fixed params+data, 87.5% of a 2x Transformer. Scaling law: loop count and data grow **in tandem** at fixed FLOPs. | Fixed params+data, **more FLOPs/token** — not an isoFLOP-density win. Stability is empirical, late-spike history included. | VISITED (abstract + HTML excerpts) |
| Iso-depth scaling law, Schwethelm et al. 2026, arXiv:2604.21106, https://arxiv.org/abs/2604.21106 | Prelude-recur-coda, effective depth fixed at 20, r∈{1,2,4,8}, 116 runs, ~50x compute. Fit `L = E + A(Nonce + r^φ Nrec)^−α + B D^−β`. | **φ=0.46 [0.41,0.53]**: one recurrence worth ~half a unique block. At r=4 a 410M looped model matches a 580M non-looped loss at the training cost of a 1B model. **TBPTT lowers φ to 0.38; hyperconnections raise φ to 0.65.** | The anti-loop result for LM loss at matched compute. TBPTT tension with Part II must be faced (§6). | VISITED (abstract + §1/§3 excerpts) |
| MoR, Bae et al. 2025, arXiv:2507.10524, https://arxiv.org/abs/2507.10524 | Shared stack + per-token router choosing recursion depth; recursion-wise KV (only active tokens' KV per depth). Middle-Cycle sharing. | At 16.5e18 train FLOPs: MoR-2 (167M non-emb) FineWeb NLL beats 315M vanilla (2.7511 vs 2.7824 in LOOPS-LITERATURE's reading); fixed recursive baselines at same budget 2.81-2.88. | Win includes a tokens channel (27B vs 20B tokens at same FLOPs) and attention sparsity. It is routing, not uniform looping. | VISITED (abstract, §3.1 excerpts) |
| UT / DEQ / COCONUT / Relaxed Recursive / ALBERT | — | — | — | UNVISITED this session; see `LOOPS-LITERATURE.md` §1-4. Not load-bearing for the spec below. |

Cross-paper convergence, stated plainly: **no uniform weight-tied loop beats distinct depth
on held-out LM loss at equal FLOP** (iso-depth φ=0.46; LOOPS-LITERATURE §5). Published wins
are (i) reasoning/test-time compute (Huginn, Ouro), (ii) parameter/byte economy at fixed
logical depth (Huginn vs Ouro, Parcae at fixed params), (iii) fixed-point efficiencies —
TBPTT cost, terminal-KV sharing, prefill distillation (Part II), and (iv) routing/sparsity
(MoR). Therefore the adoption bar for our loop cannot be "beats DEEP BPB at isoFLOP".
It is: **near-parity BPB (≤+0.03) with materially fewer resident parameters, plus a
non-degrading test-time depth axis DEEP does not have.** Both halves are required;
either alone has precedents that did not survive contact with our harness (DEQ: stability
without quality; B-none: quality on seen depths without a pass axis).

## 4. Why ours fails, mapped to the recipe (each row measured internally)

| Recipe element | What we ran | Measured consequence |
|---|---|---|
| Middle core + untied prelude/coda | Whole-stack loop or whole-model replacement (`h <- norm(Block(h))`, `LOOP-CLOSED` root cause: norm idempotent after pass 2, gate never read) | Fixed point reached at P2; passes 3+ change state by ~1e-6..1e-8 (`LOOP-PASS64`, `LOOP-CLOSED`). |
| Persistent injection, orthogonal + spectrally constrained | Additive anchor `h <- (1−λ)h + λx0`, λ init 0.1; x0 RMS 0.035 vs unit-RMS B(h) ⇒ anchor is 0.35% of state (`LOOP-FINAL`); learned λ by pass stayed 0.0989-0.0995 because no gradient survives past P2 (`LOOPS-MATH`). Production anchor+gate form still drifts input-insensitive by P32 (`LOOP-REALTEXT`). | Injection decorative in pure form; insufficient in residual form. Parcae's diagnosis (injection spectral norm is the stability knob) and Part II's OrthoInj (parallel component removed so injection strength is pass-invariant) were never tried. |
| Sampled depth | Fixed P=6 (proto), P=2 (production), P=16 (D2). Sampled variants tested late: Uniform{1..32} destroys learning; log-uniform CAP8 (mean 2.9) recovers only half of fixed-6 seen-depth accuracy (`LOOP-INJECT` iter5). | Fixed-depth training is exactly Part II's failure case (R64 extrapolation >25% PPL worse; here: degradation from P4). CAP8's weakness is confounded: per-pass-capacity training at mean ~3 passes mostly trains a shallow solution, and it kept per-pass CE + no OrthoInj + no prelude/coda. |
| TBPTT last b | Full BPTT everywhere except CAP8-TBPTT (detach every 4, on B-none, per-pass CE kept): neutral, norm ratio unchanged (`LOOP-INJECT` iter5b). | TBPTT alone on the wrong form does nothing — consistent with Part II: truncation shapes the fixed point when injection is present and depth is sampled; it is not a standalone fix. |
| Loss placement | Uniform per-pass CE (w=0.5): bought 0.0023 BPB over w=0 at P≥2 for −13% throughput and −1.19 BPB at P1 (`LOOP-CLOSED`). Huginn: coda-only loss. Ouro: exit-weighted losses + entropy. | Same-target supervision teaches idempotence: optimal strategy is converge-and-stop (spread 0.001 CE). This is a task-specification error, not an architecture error (`LOOPS-MEANINGFUL`). |
| State boundedness | Residual no-norm: RMS 66@P8 (proto), 4.4->120.7@P32 (production). Pure+norm: collapse. Spectral cap 0.9 on FFN only: inert for depth, +30% speed when removed (`LOOP-FINAL`); cap in LOOP-INJECT ladder suppressed retained distance x1.75 when present, no accuracy effect. | The cap we had constrained the wrong matrices (FFN weights, not the injection map). Parcae constrains A (injection), Part II normalizes e and projects the carry. |
| Config integrity | 13 ModelConfig fields had no parser; loop claims/simulations ran with the asked-for mechanisms off (`TECHNOLOGIES §8`, fixed by `test_config_keys.py`). | Every pre-`09a664e` number describes residual-without-supervision. Any new run needs flag-on counters, not config intent (§5 checker). |

One internal result points the other way and must not be lost: **scan** (different slice per
pass, KDA state carried) is at BPB parity with one-pass at 2.6x the 12-pass throughput and
2 MB state at 256k context vs 3.6 GB KV (`TECHNOLOGIES §4`, `LOOPS-DEPTH`). Scan changes the
input per pass, so passes cannot repeat each other. It is a context mechanism, not depth —
and it is the fallback if the §5 run fails.

## 5. Decisive experiment (single medium run, ≤1 GPU-hour) + CPU pre-screen

### 5.1 CPU pre-screen (≤30 min, gate for spending the GPU hour; stability only)

Add one arm to the existing `loop_inject_proto` harness (implementer's seam): B-none form
plus (i) orthogonal injection with q = RMSNorm(token embedding output), (ii) depth sampled
per batch from capped log-normal-Poisson mean 3 cap 32, (iii) TBPTT detach before the last
2 passes, (iv) final-pass CE only. 4000 steps, seeds 0,1, threads=4.
Pass gates (all must hold; accuracy at d6/d8 is **not** a gate — every arm including DEEP is
at chance there, so it cannot distinguish forms):
OrthoInj dot check |<Qh,q>| < 1e-5·||q||²; state RMS ratio P32/P8 < 2; two-input relative
distance at P32 in [0.2, 0.95] (input retained, not frozen); median ||dCE_final/dh_1|| > 1e-3;
no NaN; sampled-depth histogram logged with mean in [2.5, 3.5].
Fail ⇒ fix the seam on CPU; do not spend GPU. Pass ⇒ §5.2. (TBPTT grad-zero-before-window
smoke already exists in CAP8-TBPTT; reuse that check.)

### 5.2 GPU decisive run LOOP-H (one new arm; DEEP baseline already paid)

Reuse `looprt_loop.toml` skeleton verbatim (d768, ternary+nvfp4, embed_rank 128, MoE 1+1,
TokenBin hard15, seed 7, lr 1e-5 WSD, 8192 tok/step) — the LOOP-REALTEXT DEEP arm
(1817s, journal BPB 1.565519@6000) is the comparator; its step-4000 ckpt rescore
(1.762329 vs journal 1.763146) calibrates journal-vs-ckpt offset ≈0.001 for the non-loop
arm, so journal comparison is admissible with the ckpt rescore also reported.

- **Topology:** prelude 2 untied + recurrent core 4 tied + coda 2 untied = **8 resident
  distinct layers** (vs DEEP 12). Core blocks are the existing residual pre-norm blocks;
  no post-LN on carried state (iter3 lesson); sandwich-in-block is a v2 gap, disclosed.
- **Injection (every recurrence):** q = RMSNorm(prelude output e) per token;
  ζ = h − (<h,q>/||q||²)·q + q (OrthoInj with Λ=I); s' = Core(ζ). s0 = 0 (deviation from
  Huginn's random init disclosed; Part I found random init mixed/negative; path-independence
  is instead *checked* at eval by perturbing s0, §5.3).
- **Depth:** per-microbatch R ~ capped log-normal-Poisson, mean 3, σ=0.5, cap 32
  (lockstep deviation from Parcae per-sequence sampling disclosed; v2 if loss spikes).
  Mean block applications/token = 2 + 4·3 + 2 = **16**. Steps = **4500**
  (4500×16 = 6000×12 DEEP applications; tokens 36.9M vs DEEP 49.2M — isoFLOP-total,
  the standard iso-depth comparison; the token shortfall is the treatment, stated).
- **Loss:** final-pass CE only (`loop_loss_weight=0`, production pretrain default).
  No per-pass CE. No stagger, no tape, no spectral cap — one bundle, changed once.
- **Backward:** TBPTT detach before last **b=2** passes (Part II fixed-depth result;
  b=4 is the named follow-up if LOOP-H passes stability but misses the BPB gate, since
  Part II's sampled-depth table has b≥4 ≈ full BPTT).
- **Wall estimate:** LOOP-REALTEXT LOOP arm took 1645s at 6000×12 applications;
  LOOP-H is the same total applications ⇒ ~28 min train + ~6 min eval/probe ≈ **35 min
  < 1 GPU-h**. DEEP baseline is not rerun.

### 5.3 Primary gates (all from fresh ckpt rescore, `pass_curve --weights live --batches 8`)

- **G1 fixed point:** BPB(R32) ≤ BPB(R3) + 0.02 **and** BPB(R8) ≤ BPB(R3) + 0.01;
  state RMS ratio R32/R8 < 2; two-window relative divergence at R32 > 0.10
  (input still matters); s0-perturbation BPB at R8 within 0.02 of unperturbed.
- **G2 isoFLOP quality:** BPB at R=3 (mean trained depth) ≤ DEEP 1.5655 + 0.03 = **1.5955**
  (ckpt basis; journal basis reported alongside).
- **G3 test-time value (report, soft gate):** BPB(R8) < BPB(R2) − 0.02. Pass ⇒ usable
  test-time compute axis. Fail with G1+G2 pass ⇒ adopt as byte-economy loop only.
- **Integrity counters (must all fire, else run is void regardless of BPB):** sampled-R
  histogram mean ∈ [2.5,3.5] with cap-32 hits >0; TBPTT detach count >0 and grad exactly 0
  before window (smoke); OrthoInj applied count = ΣR over steps; OrthoInj dot residual
  < 1e-4·RMS(q)² on a probe batch; config round-trip test green for every new field.

Outcomes: **G1+G2 pass → adopt LOOP-H form** for the next pretrain; v2 ablations
(per-sequence sampling, Parcae decay-Λ, b=4, learned prior) only after. **G1 pass,
G2 miss by ≤0.10 →** loop is an inference-scaling mechanism only; next single experiment
is hyperconnections (φ=0.65, the one genuine capacity lever in the iso-depth study),
not another loop variant. **G1 fail → kill** loop-for-BPB (12th mechanism); keep scan,
distinct depth, and tape-for-recall. No second GPU run on variants before this verdict.

## 6. Spec sheet

**Mechanism (exact):** `e=P(x)` (2 untied blocks); `q=RMSNorm(e)`;
`s_0=0`; for t=1..R: `ζ_t = Q_q s_{t-1} + q`, `s_t = Core(ζ_t)` (4 tied residual blocks);
`p=C(s_R)` (2 untied blocks + head). R sampled per microbatch, capped log-normal-Poisson
(mean 3, σ=0.5, cap 32). Loss = CE(p, next-token) at final pass only. Backward through
last 2 recurrences; earlier states detached (forward values unchanged).

**Lean-candidate invariants** (statements only; nothing here is proved about a trained net):
1. *Provable pure math:* Qq is symmetric, idempotent (Qq²=Qq), ||Qq||≤1, and <Qq h, q>=0,
   hence <ζ,q>=||q||² exactly (ε=0). Exit distributions if added later: pφ(t)≥0, Σpφ=1.
2. *Conditional (hypothesis ||∂sF||≤ρ<1, unproven for our block):* Banach — unique fixed
   point s*(e) with ||s_t−s*|| ≤ ρ^t/(1−ρ)·||s_1−s_0||; path independence
   ||s_t(s0)−s_t(s0')||→0 geometrically; TBPTT tail bound
   ||(I−J)^−1 − Σ_{k<b}J^k|| ≤ ρ^b/(1−ρ). State the hypothesis in any Lean statement;
   do not claim ρ<1 for the transformer block (residual adds + LN gains compose above
   per-matrix caps — `LOOP-DEQ` limitation, carried).
3. *Empirical checker only:* fitted tail rate ρ_emp = exp(slope of log mean|Δs|) over a
   late pass window <1 (LOOP-DEQ D1 measured 0.983); norm boundedness ratios; two-input
   distance retention. These are measurements with windows printed, not theorems.

**Verify / checker:** extended `test_config_keys.py` round-trip for new fields; counters
above (flag-on ⇒ counter grew, per AGENTS.md rule — the §8 defect lesson); fresh-ckpt
rescore via `tools/pass_curve.py --weights live --batches 8` plus two-window divergence
probe (as in LOOP-REALTEXT); OrthoInj dot probe; sampled-R histogram in journal.
Journal BPB alone is not evidence (LOOP-REALTEXT gap).

**Adoption gate:** G1+G2+integrity in §5.3, pre-registered. **Kill criteria:** G1 miss
by >0.05 BPB at R8/R32, or RMS ratio >3, or any integrity counter at 0, or G2 miss >0.10.
Confounds disclosed in advance: lockstep (not per-sequence) depth sampling; s0=0 (not
random); Λ=I (no Parcae decay); no sandwich norms inside blocks; ternary/nvfp4 interaction
with injection stability is untested anywhere in the literature above (all bf16) — if
LOOP-H explodes, quantization interaction is a named suspect, but that buys diagnostics,
not a second free arm. TBPTT-vs-φ tension: iso-depth φ drops to 0.38 under TBPTT while
Part II shows TBPTT b=2 is what makes fixed-depth extrapolation survivable; LOOP-H bets
the fixed-point benefit dominates at b=2 with sampled depth, and G2 is the arbiter.

## 7. Sources

- Geiping et al., Huginn, arXiv:2502.05171 — https://arxiv.org/abs/2502.05171
- Zhu et al., Ouro/LoopLM, arXiv:2510.25741 — https://arxiv.org/abs/2510.25741
- Huang et al., Done Right I, arXiv:2610.23036 — https://arxiv.org/abs/2610.23036
- Huang et al., Done Right II, arXiv:2610.06833 — https://arxiv.org/abs/2610.06833
- Prairie et al., Parcae, arXiv:2604.12946 — https://arxiv.org/abs/2604.12946
- Schwethelm et al., iso-depth φ, arXiv:2604.21106 — https://arxiv.org/abs/2604.21106
- Bae et al., MoR, arXiv:2507.10524 — https://arxiv.org/abs/2507.10524
- Internal: `train/research/LOOP-REALTEXT.md` (DEEP 1.5655 vs LOOP 1.7531/1.9378),
  `LOOP-CLOSED.md` (0.000000 gain P2->32), `LOOP-PASS64.md` (2.76517 flat, rms_diff 8e-8),
  `LOOP-INJECT.md` iters 3-6 (B-none seen-depth/LONG/CAP8), `LOOP-DEQ.md` (stable-chance),
  `LOOP-GRAPH-AUDIT.md` (early curve unverified), `TECHNOLOGIES.md` §1/§4/§8, `LOOPS-LITERATURE.md`.

Skipped, deliberately: UT/DEQ/COCONUT/Relaxed-Recursive re-verification (UNVISITED above);
any ablation ladder before the bundle verdict; reasoning-benchmark evaluation (no eval
harness claim at this scale — BPB pass-axis is the decisive axis available in ≤1 GPU-h).

---

## CPU prescreen (SS5.1, task-capped variant) — tools/loop_h_proto.py, 2026-12-13

Reuse: `LoopBlock`/`RMSNorm`/`gen_batch`/`masked_mean` imported from
`tools/loop_inject_proto.py` (+ inherited `encode_tokens`); new in
`tools/loop_h_proto.py`: LOOP-H 2+4+2 (8 resident blocks, d160), OrthoInj
`zeta=Qq(s)+q`, `q=RMSNorm(e)`, s0=0, PLN mean3 sigma0.5 cap32 (min1),
TBPTT detach before last 2, final-only CE. Deviations from SS5.1: 600 steps
(task cap; SS5.1 says 4000), seed 0 only, threads 8, batch 64, lr 3e-3.
600 steps completed, 1283.9s wall (2.14 s/step under load ~37-48), no NaN.

| P | CE (nats) | bits=CE/ln2 | acc | state RMS |
|---|---|---|---|---|
| 1 | 4.1031 | 5.9195 | .031 | 1.31 |
| 2 | 4.0384 | 5.8262 | .027 | 1.37 |
| 3 | 4.0528 | 5.8469 | .023 | 1.41 |
| 4 | 4.0561 | 5.8517 | .023 | 1.52 |
| 8 | 4.0894 | 5.8997 | .031 | 1.85 |
| 16 | 4.1282 | 5.9558 | .020 | 2.24 |
| 32 | 4.2060 | 6.0680 | .020 | 2.83 |

Counters: final CE calls 600, per-pass CE calls 0; TBPTT detach events 325,
smoke grad(s4)=0.0 / grad(s5)=0.0355 pass; OrthoInj max |<Qh,q>|/||q||^2 =
2.9e-07 (<1e-5); sampled-R mean 3.268 (hist max 14, cap32 hits 0 in 600
draws); two-input rel. distance @P32 = 0.475 (SS5.1 band [0.2,0.95]).
Verdict: PASS on SS5.1 gates (RMS P32/P8 = 1.527 < 2, orth, no NaN,
histogram, two-input); disclosed marginal miss on the task variant
RMS P32/P3 = 2.010 vs <2. Curve is flat/slightly degrading past P2
(+0.153 CE P3->P32) at near-chance accuracy (600 steps only) — stability
prescreen only, accuracy not a gate (SS5.1). Median grad-to-h1 not
measured (TBPTT makes it exactly 0 for R>2 by construction; window smoke
used instead).

## decisive run (LOOP-H proto on GPU, 2026-12-13) — NOT the SS5.2 production run

Scope deviation, stated plainly: this decisive run used
`tools/loop_h_proto.py` on GPU per task instruction (no src edits), i.e. the
synthetic ANS harness (d160, batch64, lr3e-3, seed0), NOT the SS5.2
production real-text run (d768 ternary+nvfp4, TokenBin, seed7, `dorm train`).
G2 vs DEEP real-text BPB 1.5655 is therefore not evaluable here: synthetic
"bits" (CE/ln2 on one answer token) and real-text BPB are different
quantities. DEEP was not retrained; 1.5655 is the cited SS5.2 baseline.
IsoFLOP arithmetic (SS5.2 nominal): LOOP-H 4500 steps x (2+4x3+2)=16
applications = 72,000 = DEEP 6000x12; tokens 36.9M vs 49.2M. Realized
sampled-R mean 3.108 => mean 16.43 applications/step in this run.
Proto fixes added for this run only: `--device cuda`, device-safe target
moves, checkpoint-every-500 + 60-min wall-cap stop, threads<=4 on GPU.

GPU gate: poll1 both GPUs >2GiB others (GPU0 3441MiB, GPU1 3633MiB);
poll2 (03:32:33) GPU0 1787MiB — pinned GPU0 only (RTX 5070 Ti), others
never killed. 4500/4500 steps, train wall 353.2s (0.0785 s/step, threads=4),
no NaN, load1 ~25 during run. Artifacts: `runs/loop_h/` (9 ckpts + log +
result.json, 86MB).

| R | CE (nats) | bits | acc | state RMS |
|---|---|---|---|---|
| 1 | 3.2140 | 4.6368 | .066 | 4.054 |
| 2 | 3.1779 | 4.5848 | .059 | 4.408 |
| 3 | 3.1652 | 4.5664 | .070 | 4.597 |
| 4 | 3.1638 | 4.5644 | .074 | 4.686 |
| 8 | 3.1532 | 4.5491 | .074 | 4.798 |
| 16 | 3.1613 | 4.5608 | .059 | 4.898 |
| 32 | 3.1900 | 4.6022 | .059 | 5.186 |

Counters: final CE 4500, per-pass CE 0; TBPTT detach 2317, smoke
pass (grad s4=0.0, s5=0.0308); OrthoInj max rel. dot 1.42e-06; sampled-R
mean 3.108, cap32 hits 0 (PLN mean3 essentially never reaches 32 in 4500
draws — SS5.3 cap-hit integrity item cannot fire at this scale);
two-input rel. distance @P32 = 0.186 (below SS5.1 band [0.2,0.95],
disclosed). RMS P32/P3 = 1.128 < 2 (P32/P8 = 1.081).

Gate verdicts (applied literally to proto-proxy bits): G1 FAIL —
bits(R32)-bits(R3) = +0.0358 > 0.02 (RMS conjunct passes, BPB conjunct
fails); G2 FAIL numerically (4.5664 > 1.5955) but invalid comparison
(synthetic vs real-text). Per instruction: G1 fail = kill loop-for-BPB,
keep scan. Production SS5.2 run remains unexecuted (needs src LOOP-H);
this proto result does not by itself kill the production form, and this
section does not claim it does — but under the task's gate rule the
verdict recorded is kill/keep-scan.

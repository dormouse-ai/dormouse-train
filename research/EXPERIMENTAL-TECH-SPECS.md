# EXPERIMENTAL-TECH-SPECS — spec → Lean invariants → external verify → gate → adoption

Date: 2026-12-13. Design-only sweep (trace/grep/read; no code edits, no runs).
Rule: no technology is adopted on intuition. Each sheet gives (1) mechanism,
(2) measured status with doc cites, (3) formalizable invariants (Lean ≤1wk =
realistically provable in a week; PAPER = statement exists but proof needs
learned/empirical premises), (4) external verifier (checker in `verify/` style:
stdlib+numpy only, MUST NOT import `dormouse_train`; reads exported JSONL
traces/checkpoints), (5) smallest decisive gate + est. cost, (6) adoption rule,
(7) integration point if adopted. Status tags: REJECTED-MEASURED /
PARTIAL / NOT-TESTED-AT-SCALE. UNVISITED if no source doc existed (none below).

---

## 1. Elastic loops / MoR adaptive depth
1. Mechanism: shared block iterated P times; per-token router exits early paying fixed external λ·passes (ELASTIC-LOOP damped gate; ADAPTIVE-LOOP MoR hazard head, λ fixed, never learned).
2. Status: PARTIAL (undertrained-regime only). ELASTIC-LOOP:500-step seed0,
   d6 all arms at chance (.000–.036, chance .016), Gate1 tape−loop −1.2pts
   (bar +10) FAIL, Gate2 P32−P8 −3.2pts FAIL, norm 6.1→123.5@32, converged
   fraction 0.0. ADAPTIVE-LOOP:300-step salvage, router 100% exit@1, r=0.0
   passes-vs-depth, oracle-match 0%; gates NOT SHOWN/inconclusive at horizon.
   Full 4000-step×2-seed protocol UNRUN in both docs.
3. Invariants: (a) budget identity Σ_t alive_t = E_passes and per-token cap
   ⇒ mean ≤ cap [Lean ≤1wk, arithmetic]. (b) exit monotone: alive_{t,p+1} ≤
   alive_{t,p} [≤1wk]. (c) router spend grows with difficulty [PAPER — needs
   trained-backbone premise]. (d) damped update h_p−h* contracts [PAPER here;
   see DEQ sheet].
4. Verifier `verify/elastic/`: inputs exported per-token exit trace + FIXED
   pass-accuracy curve JSON; oracle = independent recompute of mean passes,
   exit histogram, frontier dominance @matched mean passes; PASS if dominance
   ≥5pts @d6 and r(passes,depth)>0.3 and exit@1<90%.
5. Gate: 4000 steps ×2 seeds, λ∈{0.01,0.02,0.03} + decoupled-router arm.
   Est: ~10–17 min/arm-seed uncontended CPU (ELASTIC-LOOP:106-108), ≈3–5 h total.
6. Adopt iff gate 4 passes at 4000 steps both seeds. Kill permanently iff
   router still collapses exit@1≥90% ORACLE-flat at 4000 steps with oracle
   headroom ≥10pts (FIXED pass-8 minus pass-1).
7. Integration: `src/dormouse_train/model/mor.py` + `loops.py` (router head,
   hazard threshold, MissingReport counters for exit histogram).

## 2. DEQ infinite loops (damped fixed-point to P=128)
1. Mechanism: iterate shared block to fixed point h*=F(h*,x) with per-token
   sigmoid damping g∈[0.05,1] and per-matrix σmax≤1 cap; read out at any P.
2. Status: REJECTED-MEASURED (harness scale). LOOP-DEQ: D1 P8 d2 .048 vs
   DEEP8 .816 (−76.8pts); extrapolation d6 P16→P64 −0.6pt FAIL; adaptive
   passes 54.0@d3 vs 56.6@d6 (depth-blind); DEEPWIDE equal-params wins d3 by
   ~43pts. Tail ρ(D1)=.983 measured, but cap is per-matrix, "not a Jacobian
   contraction proof" (LOOP-DEQ:270-272). Seed1 truncated → 1 seed.
3. Invariants: (a) if F is q-contraction (q<1) in the used norm, unique
   fixed point + ‖h_p−h*‖≤q^p‖h_0−h*‖ [Lean ≤1wk abstract Banach/geometric].
   (b) damped map with g∈[gmin,1] preserves contraction q'≤1−gmin+gmin·q
   [≤1wk]. (c) per-matrix σmax≤1 on linears ⇒ joint map contraction [PAPER/
   FALSE in general — needs block Jacobian bound; counterexample exists].
4. Verifier `verify/deq/`: inputs two-input state-distance-by-pass trace;
   oracle = numpy recompute of tail ratio ρ=‖Δh_{p+1}‖/‖Δh_p‖ and two-input
   distance; PASS (mechanism sane) iff ρ<0.99 sustained AND distance stays
   ≥1e-3·norm-scale (not input-independent point, cf LOOP-PASS64 8e-8).
5. Gate: none needed for adoption (rejected); decisive retest = D1-minus-
   branch-norm arm at 4000 steps seed0, ≈16 min CPU (973s D1 arm, LOOP-DEQ:289).
6. Adopt iff retest beats DEEPWIDE equal-params at d2/d3 by ≥5pts AND ρ<1.
   Kill permanently (loop-as-depth claim) if retest within noise of D1 —
   already met on 3 of 4 comparisons.
7. Integration: `model/loops.py` loop forms + spectral cap in `model/clamp.py`.

## 3. JEPA (all variants — why closed)
1. Mechanism: predict future step latents ẑ_{m+1}=P(z_m) in abstract space, SIGReg/LN-sphere anti-collapse, decoder readout; variants pure (P), hybrid aux (H), faithful 4-role curriculum (v4), text cf-contrastive.
2. Status: REJECTED-MEASURED, line closed. JEPA-PURE-VS-HYBRID: P text BPB
   +17.9% vs LM, synth d6 .026=chance, JEPA MSE→0.02 shortcut (latents encode
   only given op/arg); H d6 .057 vs .70 gate. JEPA-FAITHFUL v4: pred d6 .076
   vs .30 bar, gold .115/.151, MSE rises pos3→6 .235→.681. JEPA-INTEGRATION
   800-step A/B: endpoint worse 1.3207 vs 1.2898, weight stays 0.0.
   TEXT-JEPA-V4: all gates FAIL except cos-dist. JEPA-SEG-FIX: real-data
   cos-dist 0.0029 vs 0.0131 control (0.22×) FAIL.
3. Invariants: (a) LN-sphere: ‖z‖=√d after LayerNorm [Lean ≤1wk, linear alg].
   (b) on sphere, ‖z−z'‖²=2d−2⟨z,z'⟩, triangle-inequality discrimination
   bounds [≤1wk]. (c) SIGReg variance floor ⇒ no collapse [PAPER — needs
   batch-distribution premise]. (d) rollout error compounds ≤ Σ_k Lip(P)^k·ε
   [≤1wk given Lip bound; Lip of learned P is PAPER].
4. Verifier `verify/jepa/`: inputs exported latent traces; oracle = numpy
   shuffle-ablation (rolled pred chain must collapse to chance) + gold-vs-pred
   readout gap; PASS iff pred-chain d6 ≥0.30 with shuffle at chance.
5. Gate: closed — no rerun authorised (JEPA-FAITHFUL:512-518). Reopen cost
   iff new prerequisite: 2000+1000-step v4 protocol ≈23 min/seed GPU.
6. Adopt iff a *new* predictor objective beats the v4 numbers above, not a
   retune. Permanently dead as primary objective; aux weight>0 only if an
   800-step A/B beats control endpoint (current: worse).
7. Integration (dormant): `model/step_jepa2.py`, config `step_jepa_weight=0.0`.

## 4. Content tape
1. Mechanism: shared external cell bank; tokens write/read by content
   addressing across loop passes (vs shift addressing = positional counter).
2. Status: PARTIAL. TAPE-PROD (GPU, 5000 steps, 27.9M params): content copy
   exact16/32 = 196/197 vs shift 199/197 (Gate1 FAIL −3 docs); ablation no-op
   on copy (read unused); reverse content 200/200 vs shift 3/9 but TF
   0.938/0.970 = decoding cascade, single seed, confounded. Extrapolation to
   64: exact 0/200 every arm. TAPE-INMODEL tiny: 0/200 all lengths, TF32 .126.
   TAPE-TURING-TRUTH: read share 0.03% of output, length-gen 0%.
3. Invariants: (a) causality: read at pass p sees only writes from passes ≤p
   and tokens ≤ current position [Lean ≤1wk, list-induction on write order].
   (b) counter identity content_reads=(passes−1)·Σwidths [≤1wk].
   (c) zero-read ablation changes output iff tape_module ≠ 0 on the path
   [≤1wk definitional]. (d) content beats shift at length L [PAPER — learned].
4. Verifier `verify/tape/`: inputs exported read/write traces + zero-ablated
   outputs; oracle replays addressing in numpy, checks (a)(b) exactly and
   ablation delta; PASS iff copy-ablation collapses ≥20pts (reverse already
   −39/−78pts, TAPE-PROD:47).
5. Gate: 2nd seed × copy+reverse at TAPE-PROD config. Est ≈450–680s/arm GPU,
   ≈40 min total. Plus length-64-in-training arm for extrapolation clause.
6. Adopt iff content > shift by ≥10pts exact AND zero-read collapses copy.
   Kill content addressing (keep shift only) iff seed2 replicates the tie +
   no-op ablation on copy.
7. Integration: `model/tape.py` (`Tape`, `apply_tape` in `loops.py`).

## 5. IVF episodic memory (KeyStore adjacent)
1. Mechanism: keys clustered (k-means IVF); query probes p nearest clusters,
   exact-rescores leaves only — sublinear exact-ish retrieval over a store.
2. Status: PARTIAL. PYRAMID-IVF (offline numpy, real KDA keys 262144×64,
   1 head/layer, 256 queries): PASS real keys recall@1 1.000 @3.79% scanned
   (p=64), FAIL isotropic Gaussian 0.766 @6.41% (0.531 independent); wall at
   p64 6.3× SLOWER than exact GEMM scan. KeyStore sibling (exact store, not
   IVF search): KEYSTORE-PRETRAIN-WINS −0.0216 BPB in pretrain, zero-read
   −0.0275, margin over gate 0.0016, single seed. In-model IVF-at-scale untested.
3. Invariants: (a) probed set ⊆ all keys, rescore argmax = exact argmax over
   probed set [Lean ≤1wk, finite argmax]. (b) scanned fraction ≤ Σ_{probed}
   |cluster|/N ≤ p·max|cluster|/N [arithmetic ≤1wk]. (c) block-causality:
   store write at t invisible to queries <t [≤1wk]. (d) recall≥0.95 @≤10%
   scan [PAPER — needs clustering premise on real keys].
4. Verifier `verify/ivf/`: inputs exported q/k dump + probe lists; oracle =
   exact numpy scan argmax; PASS iff recall@1≥0.95 AND scanned≤10% AND wall
   ≤ exact scan (current impl fails wall clause).
5. Gate: (i) offline wall-optimised (sorted layout/batched gather) on same
   dump, ≈1 h eng; (ii) in-model 2-seed pretrain A/B replicating KeyStore
   −0.0216 BPB (±0.01) — cost = one short pretrain pair (days-scale, shared).
6. Adopt iff (i) passes wall clause AND (ii) BPB win replicates seed2.
   Kill IVF search (keep exact KeyStore) iff wall clause fails after layout
   fix, or recall collapses on a second checkpoint's keys.
7. Integration: `model/ivf.py` (exists, unused by measurement), `model/keystore.py`.

## 6. MTP speculative heads
1. Mechanism: extra heads predict t+2..t+k (shared or separate); used as
   auxiliary loss and/or draft for speculative decoding verification.
2. Status: REJECTED-MEASURED (parallel forms, 17.8M scale) / sequential form
   NOT-TESTED-AT-SCALE. MTP-DEAD: shared M2/M4 BPB 1.758/1.979 vs control
   1.362 (+0.40/+0.62 worse); separate M4 neutral 1.356 but +137% step time;
   acceptance@2 10.84% shared / 2.87% separate vs 40% bar. MTP-PROTO:
   sequential λ=0.3 PASS on synthetic only (acceptance@2 58.5%, −0.98% CE);
   text sequential untested. Doc's own caveat: 17.8M below visibility threshold.
3. Invariants: (a) draft head k sees no input >t (mask triangularity)
   [Lean ≤1wk]. (b) speculative verify = exact target distribution iff
   accept rule is the standard rejection rule [≤1wk given prob. lemmas;
   full version PAPER]. (c) acceptance ≥40% [PAPER — empirical]. (d) main-head
   CE not degraded by aux loss [PAPER].
4. Verifier `verify/mtp/`: inputs exported draft/target token pairs; oracle =
   independent greedy-verification accept-rate recompute; PASS iff
   acceptance@2≥40% AND main-head BPB ≤ control at equal wall.
5. Gate: sequential-MTP text pilot ≥30M tokens, 2 seeds, equal-wall BPB.
   Est: short pretrain pair, GPU-hours (MTP-PROTO:106 names ≥30-min window).
6. Adopt iff acceptance≥40% AND BPB ≤ control−0.005 at equal wall. Kill
   permanently iff sequential form also <15% acceptance at ≥100M scale.
7. Integration: `model/mtp.py` (exists); loss wiring in `model_loss.py`.

## 7. CSA/HCA sparse attention
1. Mechanism: HCA compresses groups of m′=128 KV into latents (dense attend);
   CSA lightning-indexer selects top-k blocks (lightning indexer, m=4) + exact
   8192 window (DeepSeek-V4 style interleaving, CONTEXT-CSA-HCA §2).
2. Status: REJECTED-MEASURED as zero-shot plug-in / NOT-TESTED-AT-SCALE
   trained-from-scratch. CONTEXT-CSA-HCA: pure HCA relerr 0.69–0.92 tiled vs
   ≤0.05 gate, c=32 also fails (0.71–0.91), best hybrid 0.230. GQA-SHARP:
   0/4 GQA layers pass mass≥0.99 ∧ relerr≤0.01 @≤10% scan (oracle also fails
   layers 2/5/8 — diffuse, not a selector problem).
3. Invariants: (a) compression causality: latent_i depends only on block ≤i
   [Lean ≤1wk]. (b) coverage partition: window ∪ selected blocks disjoint,
   scanned fraction = (8192+k·m)/T arithmetic [≤1wk]. (c) indexer top-k is a
   function of q and block means only [≤1wk]. (d) relerr≤0.05 vs exact attn
   [PAPER — learned compressor premise].
4. Verifier `verify/csa/`: inputs exported q/k/v dump; oracle = numpy exact
   attention; PASS iff relerr≤0.01 AND mass≥0.99 @≤10% scan on ≥3/4 layers
   (SUPERADAPTIVE S2 gate, same numbers).
5. Gate: short from-scratch compressed-training run (learned compressor),
   then GQA-SHARP protocol on its checkpoint. Est: ≈88–156s/layer-variant
   measurement (CONTEXT-CSA-HCA:415) + training run (GPU-hours).
6. Adopt iff verifier passes on a compression-TRAINED checkpoint. Kill
   permanently iff it fails again post-training → window-only fallback.
7. Integration: `model/gqa.py` layers 2/5/8→HCA, 11→CSA per plan; period-4
   pattern slot in `config.py` beside attn kinds.

## 8. TTT-Linear fast weights
1. Mechanism: per-sequence fast matrix W updated by inner GD on ℓ(W;x)=‖f(θKx;W)−θVx‖² within the forward; tests whether error-correcting writes beat gated-delta accumulation (paper claim domain = LM perplexity).
2. Status: REJECTED-MEASURED as KDA replacement (consistent regime) /
   update-heavy regime NOT-TESTED. TTT-LINEAR: TTT≈gated delta (<1pt, G1
   needs +10/15); lin at oracle bound .9555 vs ttt gap +.131 unrealised;
   stale >512 associations collapse .06–.10 (ttt/gated) vs .71 (lin); g2
   stability exact (‖W‖ flat 14.8→15.1 @32k). Paper's update-heavy claim
   explicitly silent in proto.
3. Invariants: (a) ‖W_{t+1}‖ ≤ ‖W_t‖+η‖grad‖; with η̄≈0.42 logged and grad
   clipped, ‖W‖ bounded over T chunks [Lean ≤1wk abstract]. (b) dual-form
   chunked train ≡ sequential primal (chunk-frozen grad semantics) [≤1wk
   equational, if stated carefully]. (c) TTT > gated delta on remapping
   streams [PAPER — the empirical claim itself].
4. Verifier `verify/ttt/`: inputs exported W-traces + recall probes; oracle =
   numpy LS-oracle bound per arm; PASS iff within-arm gap ≤2pts AND beats
   gated delta ≥10pts on a remapping (value-overwrite) stream.
5. Gate: remapping-stream recall test (values overwritten mid-sequence),
   2 seeds ≈ proto wall (minutes CPU). Decisive for the paper's actual claim.
6. Adopt iff verifier passes on remapping stream. Kill permanently iff lin
   accumulation still ≥ TTT there (consistent-regime result already kills
   the KDA-replacement slot; no complement slot per TTT-LINEAR:157-158).
7. Integration (conditional): new `model/ttt.py`, `"ttt"` in ATTENTION_KINDS
   (`config.py:38`), dispatch `model/block.py:137`; graph-capture dual only.

## 9. Latent-step compression
1. Mechanism: replace token sequence by K latent slots/paragraph trained
   with reconstructing decoder; bank FLOP saving E× if decoder cheap.
2. Status: REJECTED-MEASURED as training sequence / PARTIAL as aux signal.
   LATENT-COMPRESS: reconstruction top-1 10.6% vs 30% gate (pooled-768 upper
   bound 10.7% — pooling is bottleneck); toy A/B +0.44 BPB equal wall;
   ranking gate PASS (latent AP 1.81× ctx256, next-step AUC .688 vs .606).
   TOKEN-EFF: C3 curriculum PASS on arithmetic, null in substance (near
   chance, predicted BPB 2.810 vs L1 1.615).
3. Invariants: (a) counting bound: K slots × b bits < H(paragraph) ⇒
   reconstruction error >0 explicit finite pigeonhole version [Lean ≤1wk
   for finite alphabet]. (b) rate–distortion lower bound [PAPER]. (c) latent
   ranking AUC > ctx256 probe [PAPER — empirical].
4. Verifier `verify/latent/`: inputs exported latents+decoder outputs; oracle
   = independent probe training (numpy/sklearn-free linear probe) recomputing
   AP/AUC/top-1; PASS iff top-1≥30% AND BPB ≤ token arm equal wall.
5. Gate: larger-K (K=4×128) + within-paragraph AR decoder, same two gates.
   Est: proto-scale CPU rerun ≈30 min (collect dominated 1106s/1801s).
6. Adopt iff reconstruction gate passes without spending the compression
   (tokens/slot ≥15). Kill as training sequence iff top-1 <20% at K=4×128;
   aux-objective use judged separately by AUC clause.
7. Integration: `model/token_merge.py` region / new latent encoder in
   `model/model.py` embedding path; aux-only slot near `step_jepa_weight`.

## 10. Semantic loop goals (per-pass partial supervision)
1. Mechanism: supervise pass p with the partial result after p chain ops
   (pass-aligned targets) so passes become computation steps, not refinements.
2. Status: REJECTED-MEASURED as operationalised / adapters NOT-TESTED-AT-
   SCALE. SEMANTIC-LOOP: d6 alignment ≤.052 all passes (chance .0156);
   pass-1 CE stuck 2.19 vs .62 @passes5–8; S1 d2 semantic read .424 < S0 .534;
   only signal = S1 pass-8 seen-depth .862 vs .784 (single seed, aux-
   regulariser interpretation). S2(tape)/S3(adapters) ran 1000 steps only.
3. Invariants: (a) alignment definition: read_p = partial_p on ≥80% is a
   decidable trace predicate [Lean ≤1wk]. (b) progress measure: if targets
   are partials and loss_p→0 ∀p then final correct [≤1wk conditional].
   (c) shared block without pass signal can implement increment [PAPER —
   capacity claim, empirically contradicted at this scale].
4. Verifier `verify/semloop/`: inputs per-pass probe reads; oracle recomputes
   alignment + first-wrong-partial distribution; PASS iff alignment≥.80 @d6
   passes 4–6 AND final d6 ≥.30.
5. Gate: S3 per-pass adapters at 4000 steps ×2 seeds (prescribed protocol in
   doc:231-235). Est ≈29 min completed-runs scale → ≈1.5 h full protocol.
6. Adopt iff verifier passes with adapters. Kill permanently iff S3@4000
   alignment still ≤.10 — supervision shape alone does not ground states.
7. Integration: `model/loops.py` per-pass loss (`loop_log_pass_loss` exists),
   per-pass adapters beside block in `model/block.py`.

## 11. RTI recurrent tape interpreter
1. Mechanism: loop pass = one Turing step: single-vector state + shared tape
   + head (move −1/0/+1 or content-locate); load phase writes token t→cell t.
2. Status: REJECTED-MEASURED. RTI: reverse48/copy48 exact 0.000 `(both seeds,
   G1 FAIL); head_pos_err 3.6@16→11.7@48→23.4@96 (∝n/4); learned move +0.98
   wrong direction for reverse; sort breaks 16→32 (.778→.028) despite token
   acc ≥.84 (compounding). Endpoints perfect to len96 via content locate —
   marker-locate learned, relative walk never wins vs content shortcut.
3. Invariants: (a) head invariant pos_{t+1}−pos_t ∈{−1,0,+1} [Lean ≤1wk] —
   and its content-jump violation is exactly the measured failure predicate.
   (b) tape cells written-once, addr(t)=t in load phase [≤1wk].
   (c) exact-match compounding: per-token acc a ⇒ exact ≈ a^n [≤1wk].
   (d) RTI learns algorithm (not endpoints) [PAPER].
4. Verifier `verify/rti/`: inputs head-trajectory traces; oracle replays walk
   in numpy, computes pos_err vs ideal; PASS iff pos_err ≤1 cell @len48 AND
   exact48 ≥.50 reverse / ≥.80 copy (doc's own G1).
5. Gate: none at current form (31.4 min matrix already run). Reopen only with
   forced relative-move head (no content jump): same matrix ≈31 min CPU.
6. Adopt iff forced-walk variant passes G1. Kill permanently iff forced-walk
   also exact≈0 @48 (then defect is state capacity, not addressing shortcut).
7. Integration (honest port per RTI:140-159): new TapeInterpreter owning
   (h,tape,head) in `loops.py`, replacing per-position `apply_tape`; needs
   execution-trace data, not LM loss.

## 12. Native multimodal AV (image/audio/video tokens)
1. Mechanism: modality encoders emit patch/tubelet/mel tokens inline in the causal stream (projector exists; insertion at row start per vision.py); KDA carry + 8192 GQA window over a 4M-token stream.
2. Status: NOT-TESTED-AT-SCALE. NATIVE-MULTIMODAL: projector+counters+tests exist, no encoder, no image data path, no measured learning; vision-smoke exact_val 0.0 both arms (shuffle 0.0, 1199s walls, grads >0). NATIVE-AV: token arithmetic only (audio 50tok/s→180k/h; AV hour
   2,023,200 tokens @1fps fits 4M arithmetic); mel front-end, moment-R@5,
   needle>4096, ternary-encoder delta all UNMEASURED; OCR smoke failed its
   2000-step budget.
3. Invariants: (a) stream causality: token at stream position i conditions
   only on <i (mask lemma across modalities) [Lean ≤1wk]. (b) budget
   arithmetic: tok/s × seconds ≤ window [≤1wk]. (c) placeholder positions
   carry zero loss weight [≤1wk, already unit-tested]. (d) tier-1 transfer
   (spoken digits/natural video QA above chance) [PAPER].
4. Verifier `verify/av/`: inputs exported token streams + answers; oracle =
   independent token-count + exact-match scorer (no engine import); PASS iff
   tier-0 (tones/shapes) exact ≥.80 AND shuffled-input exact drops ≥20pts
   (causal-use proof, cf vision-smoke shuffle clause).
5. Gate: tier-0 synthetic AV smoke (tones+rendered shapes, 2000 steps,
   matched shuffle arm). Est: vision-smoke scale ≈20 min/arm GPU.
6. Adopt (pilot) iff tier-0 passes with shuffle collapse. Kill geometry iff
   tier-0 passes but tier-1 spoken digits at chance (mel/tubelet geometry
   insufficient → priced variants, re-gate once, then stop).
7. Integration: `model/vision.py` projector + new `model/vision_encoder.py`
   (exists), audio/video encoders beside it; `model_loss.py` target weights.

## 13. Super-adaptive unified budget routers
1. Mechanism: one shared router trunk allocates a single per-token budget B across subsystems S1 loops, S2 sparse blocks, S3 tape, S4 IVF store, S5 JEPA drafts, S6 patch merge (SUPERADAPTIVE §1 table); cap disposes.
2. Status: NOT-TESTED-AT-SCALE (design only, SUPERADAPTIVE:3-6). Component
   evidence is negative: S1 router collapses @300 steps (ADAPTIVE-LOOP);
   S2 ships OFF — 0/4 GQA layers pass sharpness, oracle fails diffuse layers
   (SUPERADAPTIVE:101-112); λ-price provably cannot trade S3–S5 (~1000×
   cheaper than a pass) so bands, not prices, must govern them.
3. Invariants: (a) budget identity C_t=Σ_s C_{t,s}, mean≤B under hard cap
   [Lean ≤1wk arithmetic]. (b) cap enforcement: routers propose ⇒ actual
   spend ≤ cap regardless of router output [≤1wk]. (c) per-subsystem usage
   bands enforced by balance term [PAPER until trained]. (d) held-out BPB
   improves at equal mean B [PAPER — the claim].
4. Verifier `verify/super/`: inputs exported per-subsystem spend traces;
   oracle recomputes (a) exactly and band occupancy; PASS iff identity holds
   bit-exact AND no subsystem saturates its band edge on >95% tokens.
5. Gate: BLOCKED on components: S1 4000-step MoR gate (sheet 1) + S2 sharpness retest on new checkpoint (sheet 7). Joint A/B only after both. Est: sum of component gates; joint ≈1 short pretrain pair.
6. Adopt iff both component gates pass AND joint A/B beats fixed-budget
   control BPB at equal mean spend. Kill permanently if either component
   gate fails twice — unified router over dead subsystems is dead.
7. Integration: new router trunk in `model/mor.py`/`loops.py`, heads beside
   `ivf.py`/`tape.py`/`step_jepa2.py` call sites; config budget bucket.

---

## Priority ranking — formalize first (cost × decisiveness)

1. **IVF/KeyStore episodic memory (sheet 5).** Only measured quality win in
   the whole sweep (−0.0216 BPB pretrain, ablation −0.0275, KEYSTORE doc) yet
   margin is 0.0016 over gate, single seed, and the IVF search form has never
   run in-model or beaten exact-scan wall time. Invariants (probed-subset
   exactness, scanned-fraction bound, write-causality) are the cheapest Lean
   batch (finite argmax + arithmetic, days not weeks), and the external
   verifier already exists in embryo (PYRAMID-IVF numpy oracle). Decisive
   gate is offline-fast (recall+wall on a dump) before any pretrain spend.
   Ratio: lowest formalization cost, only positive measured effect to protect.
2. **DEQ/loop contraction (sheet 2) — as the loop-family licence.** One
   abstract theorem (contraction ⇒ unique fixed point, geometric rate,
   damping preserves q) plus the countermodel showing per-matrix σmax≤1 does
   NOT imply joint contraction settles the formal status of four sheets at
   once (elastic, DEQ, semantic, RTI all inherit the loop state geometry).
   Measured tail ρ=.983 and norm growth 6→123@32 say the instantiated map is
   not contractive in the used norm; formalizing exactly which norm would
   need to contract tells the 4000-step reruns (sheets 1, 10) what to enforce
   instead of spending GPU/CPU hours on hope. Cost: pure math, ≤1wk.
3. **Content tape (sheet 4).** Integration already exists and trains
   (counters exact, reverse ablation −39/−78pts), so formalization is cheap
   (causality by write-order induction + counter identity — the easiest Lean
   sheet), and it converts the one confounded result (copy tie vs reverse
   win, single seed) into a crisp falsifiable predicate: zero-read collapse
   on copy. The 2-seed gate costs ≈40 min GPU — the cheapest decisive
   experiment among all PARTIAL sheets. If the predicate fails again, content
   addressing dies cleanly and shift-only tape is the honest residue.

Deliberately NOT first: JEPA (closed; formalizing sphere bounds adds nothing
— the gates failed empirically, not formally), CSA/HCA (needs a trained
checkpoint before any invariant is load-bearing; verifier exists but gate is
a training run), MTP/TTT/latent/RTI (REJECTED-MEASURED with named binding constraints already
quantified; formalization would only re-derive the kill), AV and
super-adaptive (design-stage; no measured effect to formalize yet — sheets 1
and 7 components gate them).

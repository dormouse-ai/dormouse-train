# POST-ATTNRES-ARCH: next architecture after P1+AttnRes (650M, one 16 GB card)

Read-only design, 2026-12-18. No GPU, no code edits, no git. Tags: **MEASURED** = local journal/source; **ESTIMATE** = arithmetic from measured inputs; **PAPER** = primary claim not replicated; **DESIGN** = unrun proposal. Line budget <=200.

**Bottom line.** The measured giant lever is published Kimi Block AttnRes (`-0.4006` BPB, `3.8689 -> 3.4683`, `+53.7%` wall) on top of a local FFN shape (`ffn2` = two parallel SwiGLU 5120 with an inert top-1 router) that already lost by `-0.4975` BPB to one wide SwiGLU 10240 at 191M equal params (**MEASURED** `MOE-VS-DELTA.md`). The cheapest next signature experiment is the 2x2 `AttnRes x wide-FFN` factorial (Rank 1, ~2.4 GPU-h new arms). Nothing in the top 5 is a new mechanism of ours; the only plausible "own tech" path is Rank 2 proving the gain is fixed RMS depth renormalization, not learned depth routing. Do not call any of this own until that result exists.

## 0. What the Phase 0 `-0.40` actually ran (code audit, MEASURED)

| item | fact | source |
|---|---|---|
| Phase 0 arms | a 3.8689 (0.861 s/step, 3443 s); a2 P1+AttnRes 3.4683 (1.323 s/step, 5291 s, +53.7% wall); b2 3.7286; c2 3.9937; d2 3.9018; seed 7, 4000 steps, 8192 tok/step = 32.77M tokens | `PHASE0-VERDICT.md` |
| a2 geometry | `loop_start_frac=0.0`, `loop_end_frac=1.0`, `loop_passes=1`; `AttnResLoop(d1280, loop_layers=15, coda_layers=0)`; prelude empty, coda empty | `configs/loop_ab/a2.toml:40-43`; `model.py:55-58,132-137` |
| actual depth points | `v1 = zeros`, blocks split `half=(15+1)//2=8` and 7 into `running2` (8L) and `running3` (7L), `running4 = zeros`; final mixes `[v0,0,R8,R7,0]`. Effective depth points: **3 nonzero** (`v0`, `R8`, `R7`) + 2 zero slots, not 5 | `model.py:526-591` |
| "5 depth points" | belongs to 4 prelude/8 loop/3 coda configs (`b2/c2/d2` at frac 0.2667/0.8), never tested at P1 | `b2.toml:38-39`; `model.py` same code |
| AttnRes params | built `+9,908,480` (+1.52% on 649,638,543): `depth_q` 38,400, `final_q` 1,280, `cross_u` 38,400, `gate_P` 4,915,200, `gate_F/G` 4,915,200 each. At P1 (`prev_sums=None`) only `depth_q+final_q = 39,680` params are read; `9,868,800` gate/cross params are dead build/optimizer weight | `model/loops.py:173-189,243-274`; `model.py:451-486,546-590` |
| mix operation | per site: `vhat=v/RMS(v)`, `alpha=softmax(q·vhat/sqrt(d))`, `out=sum_j alpha_j vhat_j`; zero-init `q` gives uniform alpha; zero candidates score 0 and consume softmax mass; output is a convex mix of unit-RMS vectors, RMS <=1; plain path feeds the direction of the unnormalized cumulative residual | `loops.py:102-121`; `block.py:337-346` |
| 4/8/3 param count | `loop_layers=8,coda=3` gives `+5,292,800` (+0.81%), matching the earlier +5.3M estimate; a2's 0/1 config explains the larger real overhead | `loops.py:173-189` |
| eval noise/caveats | 16 windows x 2048 = 32,768 scored tokens on 230,195-token agentic-special heldout, SE ~0.072 BPB; single seed; 0.05 tok/param; lr 5e-6 untuned; plain curve nonmonotone 4.05->4.20->3.87 while a2 is lower at every checkpoint 249..3999; EMA on for a and a2 | `EVAL-CONTRACT-2026-12-18.md`; `run.jsonl` evals |

**Where the -0.40 can come from (H1-H4, DISCRIMINATE BEFORE OWNERSHIP CLAIMS):**
- **H1 residual hygiene (DESIGN):** unit-RMS convex mixing over depth points preserves direct O(1) access to `v0` and early sums, where plain PreNorm dilutes them as the residual norm grows; zero-init uniform alpha alone already changes the function. Predicts frozen/zero-query variant recovers most of -0.40 at same wall. Could enable a simpler, fused, faster own variant (prior art to check: RMSNorm, DeepNorm, nGPT).
- **H2 learned depth routing (PAPER):** site/token-dependent softmax weights over block sums are necessary; that is Kimi's claimed mechanism, not ours. Predicts uniform query loses >=0.05 BPB, scalar site weights recover part, input-dependent query needed.
- **H3 optimization transient (DESIGN):** gain is mostly an optimization-scale effect at untuned lr 5e-6 and 32.77M tokens; predicts attenuation on seed 8 / longer tokens / tuned LR.
- **H4 geometry artifact (MEASURED code + DESIGN):** coarse 8+7 pooling and extra zero candidates distort alpha; a real 4/8/3 (5 nonzero blocks) or masked nonzero-only mix may change the delta. Fixing/ablating this is config or ~10-line code.

The +0.462 s/step overhead for 39,680 active params is non-GEMM cost (fp32 RMS/mix kernels, extra checkpoint segments per site, per-candidate stack/softmax), not parameter FLOPs. Fusing RMS+mix into one kernel is the wall lever if AttnRes is kept.

## 1. Ranked candidates (each <=4 GPU-h at 650M, one 16 GB card)

| rank | candidate | new GPU-h | expected delta BPB (650M) | OURS? |
|---|---|---:|---|---|
| 1 | **AR-WIDE**: AttnRes + single-wide SwiGLU 10240, 2x2 factorial | 2.3-2.6 | wide -0.25..-0.50; stacked -0.6..-0.9 (2.95..3.30) | NO (published SwiGLU + AttnRes; local recipe only) |
| 2 | **AR-MECH**: uniform-query, true 4/8/3, scalar-query dissection | 3.1-3.8 | vs a2: uniform +0.02..+0.20; 4/8/3 -0.05..+0.05 | CONDITIONAL (only if uniform residual renorm matches and is novel) |
| 3 | **AR-GEOM**: per-layer (15-point) / window / rank depth mix | 3.2-4.0 | -0.10..+0.05 (finer); +0.00..+0.10 (window) | Mostly NO (AttnRes hyperparameters; minor variant) |
| 4 | **AR-x-MoE**: SG-Top1 E128 Fs256 Fe78 screen with AttnRes | 1.0-2.0 screen | isoFLOP -0.05..+0.05 (high variance) | PARTIAL (SG-Top1 gate/balance local; MoE published) |
| 5 | cheap non-signature levers (KDA:GQA, width/depth, precision/block0, vocab 64k) | 0.3-3 | <=+/-0.05 each; vocab token multiplier 1.05-1.13x | NO |

### Rank 1: AR-WIDE, `AttnRes x single-wide SwiGLU` (top pick)
- Arithmetic (ESTIMATE from MEASURED): per block `ffn2` = 2 x (3 x 1280 x 5120) + router 1280 = 39,322,880; single `d_ffn=10240` SwiGLU = 3 x 1280 x 10240 = 39,321,600; delta -1,280/block, -19,200 total (649,619,343). Nominal 6N unchanged (3.8978 GFLOP/tok) but actual routed expert executes +544 capacity rows (+6.64%, +1.284 TFLOP/step) plus router/slots in ffn2; wide deletes those. At 191M, 800 steps, seed 7: ffn2 3.6053 vs wide 3.1078 = -0.4975 BPB, wall 258 vs 273 s MEASURED. At 650M AttnRes: a2 3.4683. Additive expectation: 3.8689 - 0.4006 - 0.4975 = 2.9708 central; conservative wide -0.25 gives 3.218; quote 2.95-3.30. Wide may also cut step time slightly; AttnRes wall overhead assumed unchanged.
- Arms/cost: new B = plain+wide (moe_experts=0, d_ffn=10240), 4000 steps ~0.9-1.0 h; new D = AttnRes+wide, ~1.3-1.5 h; existing A (plain ffn2) and C (AttnRes ffn2) seed 7 as controls. Total 2.3-2.6 h one seed. Seed-8 confirmation of B/D and paired A/C rerun: +2.3-4.5 h only after screen passes.
- Gate/kill: see §2. OURS: NO mechanism; legitimate claim is empirical 650M recipe/interaction.

### Rank 2: AR-MECH, mechanism localization and partition fix
- Arms (against existing a2 3.4683): (i) `UNI` freeze `depth_q`/`final_q=0` (uniform alpha over current slots), 4000 steps ~1.4 h, ~5 lines/flag; (ii) `PART-483` config-only `loop_start_frac=4/15`, `loop_end_frac=0.8`, `loop_passes=1` (true 5 nonzero points: v0, 4L prelude, 2x4L loop halves, 3L coda; builds +5,292,800), 4000 steps ~1.4 h; (iii) `SCALAR-Q` initial ~1000-step screen (input-independent per-candidate scalar logits, ~0.37 h, ~10-15 lines). Screen 1000 steps all (~1.1 h) then 4000-step confirm of UNI/PART-483 (~2.8 h) = ~3.9 h.
- Expected: UNI within +0.02 of a2 => H1, learned depth queries unnecessary (then a fused uniform depth-mix could be own if prior-art check passes); UNI >= a2+0.05 and SCALAR-Q fails to close => H2, learned routing is Kimi's, not ours; PART-483 <= a2-0.02 => finer true 5-point geometry is a real config win (still Published AttnRes). Kill if every variant > a2+0.02 at 4000 with no wall saving.

### Rank 3: AR-GEOM, granularity/window/rank of depth mix
- Variants: per-layer block sums (15 layer sums + v0 = up to 16 normalized candidates; `block.py` already exposes `attn_write`/`mlp_write`, change `_hidden_attnres` ~40-80 LOC; wall rises with candidate count), sliding window K=2/3 most recent plus `v0` (may cut mix kernels and prevent dilution), and query sharing/low-rank (params only, not wall).
- Arithmetic/cost: 1000-step screen ~0.4-0.55 h/arm for 2-3 arms (~1.1-1.5 h), 4000-step confirm of winner vs a2 ~1.5-2.2 h; total 3.2-4.0 h. Expected finer -0.10..+0.05, window +0.00..+0.10, rank ~0.
- Gate: adopt/continue iff <= a2-0.02 at 4000 paired, or <= a2+0.01 with >=1.2x lower wall; kill > a2+0.02. OURS: mostly NO; windowed variant is incremental, zero-candidate mask is our bug-fix not a mechanism.

### Rank 4: AR-x-MoE, extreme top-1 MoE stacked with AttnRes (screen only)
- Shape E128 F_s256 F_e78: total ~652.1M, active ~81.5M (12.5%; floor 9.2% at 650M), nominal ~0.59-0.69 GFLOP/tok, ~8x nominal 6N cut (5.9-6.8x incl. core), 6.2x tokens at isoFLOP vs 4000-step dense 1.31-1.34e17 nominal FLOPs. Requires SG-Top1 non-renormalized sigmoid gate + sign-step bias balance (renormalized E8 k1 router grad 1.05e-12 inert MEASURED; local MoE 1+1 lost +0.4975 at 191M; local pilot budget below Krajewski fit range >=2.95e18 FLOPs PAPER).
- Cost: dense 800-step-equiv control 0.19 h; MoE 800 x 6.2 = ~4960 steps; with AttnRes mix plus tiny expert GEMMs step estimate 0.5-1.0 s -> 0.7-1.4 h (freeze at 1.25 s cap =1.7 h); 30-step liveness/timing 0.03 h; total ~1.0-2.0 h screen, well under 4 h for one shape. Decisive 4000-equiv is ~20-27 h, out of this slot.
- Gates: L1-L8 live (router grad finite/nonzero all layers, dead <=20%, max load <=3x mean, dropped=0, gate std>0.01, counter sum=route=tokens), peak <=14.9 GiB; screen kill if MoE > dense+0.05 BPB; decisive adopt iff <= dense-0.02 at 4000-equiv 2 seeds (FLOP-cut claim <= dense+0.01 at 8x 6N cut; wall claim needs >=1.25x). Do MoE alone first; stacking AttnRes confounds root cause. OURS: partial (SG-Top1 variant local, MoE not).

### Rank 5: cheap levers, consider but not this slot
| lever | arithmetic (MEASURED inputs) | cost | gate/kill | OURS? |
|---|---|---:|---|---|
| KDA:GQA ratio 2:1 -> 3:1/4:1 | attention 55.4M = 8.5% N; GQA core 0.079 GFLOP/tok; removing GQA saves <=4.6% F_arch | 2 arms x 4000 steps ~2.5-3 h | <=-0.02 isoFLOP, or >=5% FLOP save with <=+0.005 BPB and recall probe pass; kill >+0.02 | NO (published hybrid) |
| width/depth at fixed FLOPs | 6N fixed; current 90.8% FFN / 8.5% attn; old 3x768x6 2.695, 3x1536x6 2.690, 3x2048x6 2.739 (100M-class) | 4 widths x 4 LR x 1500 steps = 4-6 h >4 h; requires fan-in init + LR calibration | <=-0.02 isoFLOP after LR/init fix | NO |
| residual precision / block0 | hi_precision_blocks=1 (block0 int4, 14 blocks ternary); test 0 or 2 prefix blocks | 2 arms ~2-3 h | <=-0.02 isoFLOP or partition-flip; kill >+0.005 unless wall >=1.10x | NO (recipe only) |
| vocab 64k | +4.19M params (+0.65% N, +0.64% F_arch), -11.25% tokens measured (-4.91% pure vocab, -6.66% corpus-match) | CPU re-encode ~0.58 h + paired 800-2000 steps 0.2-0.5 h | >=10% fewer tokens AND dBPB/byte <=+0.01; kill if <10% or worse | NO (tokenizer exists) |
| loops/anchor | P2/P3 rejected (+0.26/+0.53 worse than a2); anchor P3 only -0.092; no P1 anchor evidence | closed | do not revive without new mechanism+spec | NO |

## 2. Decisive experiment for Rank 1 (AR-WIDE), pre-registered

**Question:** does the 191M wide-SwiGLU win transfer to 650M and compose with AttnRes, and does AttnRes replicate on the wide FFN slot?

**Design (same snapshot, same code, seed 7, 8192 tok/step, 4000 steps = 32.77M tokens, lr 5e-6 frozen, same data order/manifest, same cuda_graph/eager setting, paired same-window eval):**
- A = plain + ffn2 (existing a, 3.8689, paired control; rerun only if eval contract requires same-window per-window losses).
- B = plain + wide (`moe_experts=0`, `d_ffn=10240`) new, ~0.95 h.
- C = AttnRes + ffn2 (existing a2, 3.4683, paired control; rerun only if needed).
- D = AttnRes + wide new, ~1.45 h.
- Stage 1 new runs 2.3-2.6 h; a 30-step timing/peak preflight precedes B/D; any param/FLOP/counter mismatch voids before quality spend.

**Preconditions/accounting (MEASURED expectations):**
- External meta-count: B 649,619,343 (+/-0.1%), D 659,527,823 if 15-site geometry; if `PART-483` adopted, D's AttnRes add is 5,292,800. Report total/active params and peak GiB; peak <=14.9 GiB.
- Counters: step, tokens, lowbit_calls expected drop for one-SwiGLU FFN (no routed expert/router/slots), lowbit_flops consistent with 1x wide SwiGLU, ckpt_blocks=steps x blocks, no dropped/nonfinite; AttnRes arm active depth params 39,680 (journal note dead 9.87M gate params are unused at P1).
- Eval: fixed heldout manifest with tokens, bytes_per_token and 64-window option; log per-window losses. A 0.02 BPB claim needs 2 seeds or paired same-window replication; single-seed 16-window SE ~0.072.

**Pre-registered gates (no retuning; paired same-window deltas; lower BPB better):**
- **G-FIT:** B, D peak <=14.9 GiB; param counts within 0.1%; counters consistent; else run void.
- **G-WIDE (primary screen):** d(wide) = BPB(B)-BPB(A) <= -0.02 AND BPB(D)-BPB(C) <= -0.02. If only one arm passes, wide is not robust to the FFN slot and cannot be stacked; kill if BPB(B)-BPB(A) > +0.005 (wide fails at 650M despite 191M win).
- **G-AR (replicate AttnRes):** BPB(D)-BPB(B) <= -0.02. If AttnRes fails on wide (> -0.02), do not claim robust AttnRes, keep single arm only.
- **G-INT (interaction, diagnostic):** I = [BPB(D)-BPB(C)] - [BPB(B)-BPB(A)]. Additive if |I| <= 0.10; synergy claim only if I <= -0.05 (needs seed 8); antagonism if I > +0.10 -> pick stronger single arm, do not stack.
- **G-CONFIRM:** any adoption/public claim requires seed-8 paired confirmation of the winning contrast (B/A or D/C or D/A); seed-7 pass is screening only. If token budget allows, 131,072-token contract eval (64 windows) instead of 16.
- **G-ADOPT:** adopt D (AttnRes+wide) iff G-WIDE, G-AR, G-FIT and G-CONFIRM pass; fallback to single winner if only one passes; else keep shipped a2/plain.
- **Kill:** wide > ffn2 by +0.005 in both states -> close wide FFN; D worse than C by >+0.005 -> close stack; any gate unsatisfiable after one named retry -> report blocker, do not retune LR or seed-shop.
- Expected outcome for planning (ESTIMATE, wide uncertainty): if wide transfers at 191M magnitude, D ~2.97 BPB (range 2.95-3.30). Wall on the accepted stack should be measured on final 200 steps; if wall >=1.6x a2 with no speed fix, claim quality-per-FLOP only, not quality-per-wall.

## 3. Own-tech claim ledger after results

**Legitimate (conditional and narrow):**
1. If AR-WIDE passes: "our 650M ternary/nvfp4 KDA:GQA recipe with AttnRes and single-wide SwiGLU measured X BPB at Y GPU-h, Z seeds" as an empirical recipe/integration result. Not a new mechanism.
2. If AR-MECH H1 holds (UNI <= a2+0.02): a fixed uniform RMS depth-mix or fused residual-renormalization variant that matches AttnRes at lower wall can be presented as our simplification/variant, only after checking prior art (DeepNorm, nGPT, RMSNorm residual variants, Kimi Block AttnRes); claim the fused/cheaper implementation and measured fact, not invention of depth mixing.
3. If a Rank 3 variant beats a2 with its own mechanism+verifier and 2 seeds: claim "our variant of depth-mixed residual" (derivative, not foundational).
4. If Rank 4 SG-Top1 passes liveness and quality: claim "our SG-Top1 router gate and sign-step balance variant"; MoE family remains published.
5. Negative results are ours and citable: loop P2/P3 and anchor closure, renormalized top-1 router inertness, local eval noise floor, exact code audit showing a2 had 3 nonzero depth points and 9.87M dead gate params.

**Not legitimate:**
- "AttnRes is our own technology" or "our depth-mix over 5 points" from Phase 0: Kimi Block AttnRes is primary (Kimi Team, arXiv:2603.15031, PAPER), and a2 actually used 8+7 blocks + two zero slots, not 5 points; 4/8/3 P1 is unrun.
- "Single-wide SwiGLU is our mechanism": SwiGLU is Shazeer 2020 (arXiv:2002.05202, PAPER); ffn2 was an internal duplicate/inert-router shape, the 191M -0.4975 is a local measured recipe win only.
- "8x effective compute" as a settled claim from single-seed 32.77M-token, lr 5e-6 untuned runs at +54% wall; effective wall-adjusted multiplier is ~5x even if the gain replicates; single seed is screening.
- "MoE gives 2-4% active at 650M": floor is 9.2% from non-FFN+embed (59.8M), realistic 12.5-13%, 6-8x nominal 6N cut, quality unproven and local MoE history negative.
- "64k vocab gives BPB win" from token reduction alone: fertility is not quality; need paired BPB/byte.
- "Width/depth or precision placement is own tech" without isoFLOP/init/LR-controlled paired result; banked wall/quality enablers (speed stack, eval contract) are engineering, not architecture mechanisms.

## 4. Primary literature (PAPER, uncertain where not replicated locally)
- Kimi Team et al., "Attention Residuals", arXiv:2603.15031 (2026): Block AttnRes depth attention over block sums; our reimplementation measures -0.4006 BPB at 650M single seed, not their 48B/1.4T scale.
- Shazeer, "GLU Variants Improve Transformer", arXiv:2002.05202 (2020): SwiGLU FFN; published, not ours.
- Zhang & Sennrich, "Root Mean Square Layer Normalization", arXiv:1910.07467 (2019): RMSNorm used throughout.
- Wang et al., "DeepNet: Scaling Transformers to 1,000 Layers", arXiv:2203.00555 (2022); Loschilov et al., nGPT, arXiv:2410.01131 (2024, check ID before citing): prior art for residual normalization/renormalization relevant to H1 own-tech claim.
- Fedus, Zoph, Shazeer, "Switch Transformers", arXiv:2101.03961 / JMLR 2022; Dai et al., "DeepSeekMoE", arXiv:2401.06066 (2024); Wang et al., "Auxiliary-Loss-Free Load Balancing", arXiv:2408.15664 (2024): MoE prior art; our SG-Top1 is a local variant, untested at 650M.

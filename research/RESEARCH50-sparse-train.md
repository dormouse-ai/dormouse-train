# RESEARCH50 R03 — sparse attention trained from scratch: how training makes sharp selectors

Date: 2026-12-13. Role: researcher R03 (sparse attention). Inputs read in full:
`research/GQA-SHARP.md`, `research/CONTEXT-CSA-HCA.md`, `research/TECHNOLOGIES.md`,
`research/FRONTIER-IDEAS.md` §5–6, `research/INFINITE-CONTEXT.md` §5, plus primaries
NSA (arXiv:2502.11089), MoBA (arXiv:2502.13189), StreamingLLM (arXiv:2309.17453),
DeepSeek-V3.2/DSA (arXiv:2512.02556) and DeepSeek-V4 (arXiv:2606.19348, as
summarized from primary in `CONTEXT-CSA-HCA.md` §1). Tags: **MEASURED** = local run,
**PAPER** = primary-source claim, **DECISION** = our choice, **ARITHMETIC** = computed
from stated inputs (script in §7). No training was run for this note; the experiment
in §4 is pre-registered here, not executed.

## 0. Bold thesis

> **Sharpness is a trained property, not a selector property. A plug-in selector can
> only harvest concentration the dense loss already paid for; sparse-from-scratch
> training pays for concentration along three axes at once — it makes the true
> attention mass concentrate (fewer effective tokens), it makes block representatives
> *advertise* that mass to a cheap scorer, and it calibrates exact vs compressed
> logits inside one softmax. Our checkpoint fails plug-in sparse on all three axes,
> and every primary that works fixes exactly those axes by construction. Therefore:
> the GQA-SHARP / CSA-HCA plug-in failures refute *inference-only* sparsity on this
> checkpoint; they say almost nothing about sparse training, and the correct next
> move is a from-scratch arm with the identical gate, not a better plug-in gate.**

Falsifiable form (§4 gates): with the *same* mean-pooled gate that fails plug-in,
a from-scratch sparse arm must (a) recover needle accuracy lost by plug-in on its
dense twin, and (b) close ≥90% of its own oracle mass gap in ≥half its heads.
If it does neither in 1 GPU-h, the thesis is wrong at feasible scale and
selection should be abandoned for dense-compressed (HCA) or recurrent (KDA) carry.

## 1. Our plug-in failure, measured (what exactly failed)

Checkpoint `runs/sft_posttrain_full_r2/ckpt.pt` (12 layers, GQA at 2/5/8/11,
trained dense in 1024-token windows), 131k past, 256 queries/layer
(`GQA-SHARP.md` §1–2). Gate: mass ≥0.99 and relerr ≤0.01 at scan ≤10%, non-oracle,
≥3/4 layers.

| layer | logit std | eff. participation | top-64 mass @131k | top-64 @1k window | oracle mass @9% scan | best non-oracle @9% |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2.85 | 1200 | 0.466 | 0.940 | 0.548 | 0.325 |
| 5 | 4.80 | 255 | 0.464 | 0.981 | 0.564 | 0.390 |
| 8 | 3.12 | 342 | 0.621 | 0.962 | 0.715 | 0.486 |
| 11 | 25.25 | 1.6 | 1.000 | 1.000 | 1.000 | 0.488 (tiled) |

Two distinct failures (**MEASURED**, `GQA-SHARP.md` §0, §4):

1. **Dilution (layers 2/5/8).** Moderately sharp inside the trained 1024 window,
   diffuse over 131k: mass spread over 255–1200 effective tokens. Even the oracle
   (blocks ranked by true mass) caps at 0.911–0.959 at 36% scan. No selector fixes
   this; the *target distribution itself* is diffuse at deployment length.
2. **Selector blindness (layer 11).** Extreme concentration (participation 1.6,
   oracle 0.997 at m=8). Mean-pooled block scoring captures only 0.270 at m=8
   (tiled): one hot token does not move a 64-token mean key.

Mean-pool HCA plug-in fails additionally on **calibration** (**MEASURED**,
`CONTEXT-CSA-HCA.md` §5): pure HCA relerr 0.69–0.92 at compression 128 (gate ≤0.05),
C=32 also fails, and exact-window hybrids are *worse* than pure on layers 2/5/8
(relerr to 2.105) because unaveraged exact logits steal joint mass from averaged
compressed logits. Granularity is not binding (C32→C512 moves relerr ≤0.08): the
block mean logit simply cannot find hot tokens.

`TECHNOLOGIES.md` contains no sparse-attention measurement; its relevant results
bound the sparse layer's job. Scan (state carried per slice) reaches BPB parity at
1.33× one-pass throughput (§4) and the recipe table assigns long documents to
scan+tape, not to retrieval (§"optimal recipe"). I.e. the KDA gist already carries
everything except *exact* recall; a sparse GQA layer only earns its FLOPs if it
does exact recall the gist cannot. And §9 is the cautionary analogue: removing the
identity/dense path post-hoc (skip-free loop) collapses or trains 4× slower —
changing the attention map changes the optimization trajectory, not just inference.

## 2. How the primaries get sharp selectors by training

| mechanism | selector | what is trained that we lack | scale (PAPER) |
|---|---|---|---|
| **NSA** 2502.11089 §3.2–3.3 | scores *reused* from learnable compression: `p_cmp=softmax(q·K̃_cmp)` (MLP compressor φ, block 32/stride 16), aggregated to 64-token selection blocks, summed over GQA group heads (eq. 10); top-n=16 blocks | compressor φ + per-branch K/V + sigmoid branch gates `g_t^c`; three branches in *separate* softmaxes so the window cannot shortcut learning of compression/selection (§3.3.3) | 27B (3B active) GQA+MoE, 270B tokens @8k then 32k YaRN; loss ≤ full-attn twin; 64k NIAH perfect; decode 11.6×, fwd 9.0×, bwd 6.0× |
| **MoBA** 2502.13189 §2.2 eq. 6 | `s_i=⟨q, mean_pool(K_block i)⟩` — *identical formula to our failed plug-in* — top-k blocks, current block always selected ("shared expert") | q/k projections themselves: gate is non-differentiable, so LM gradient flows only through selected blocks; blocks that advertise poorly starve, representatives that score well get trained — a self-reinforcing loop over 10.8–36.9B tokens (scaling runs) / 100B continual tokens @1M (8B) | 568M–2.1B scaling: val-loss gap <1e-3 @8k (81% sparsity), trailing-32k gap narrows with scale; 8B@1M RULER@128k 0.7818 vs 0.7849 full (62.5% sparsity @128k); prefill ≤6.5×. **Caveat: 8B eval runs MoBA for prefill only, full attention for decode (§3.3); hybrid 90% MoBA + 10% full closes trailing-loss gap (§3.2)** |
| **CSA/HCA (V4)** 2606.19348 §2.3, via `CONTEXT-CSA-HCA.md` §1 | CSA: lightning indexer `I=Σ_h w_h·ReLU(q^I_h·K^IComp)` over separately-compressed indexer keys, top-k=512/1024 of m=4 entries; HCA: *no selection*, dense over m′=128 latents | per-channel learned compressor (softmax over slot scores `[Z+B]`), separate indexer series (scoring decoupled from core K), shared-KV MQA core, RMSNorm, sink, partial RoPE | Flash/Pro production configs; V4-Pro @1M: 27% of V3.2 decode FLOPs, 10% KV (paper-claimed) |
| **DSA indexer training (V3.2)** 2512.02556 §2.1.1 | same ReLU indexer, KL-trained | **two-stage recipe**: (1) dense warm-up, backbone frozen, indexer only, loss=KL(dense head-aggregated ‖ softmax(I)), lr 1e-3, 1000 steps×16 seqs×128k = 2.1B tokens; (2) sparse stage, KL restricted to selected set, indexer input detached | inherited by V4 CSA |
| **StreamingLLM** 2309.17453 §3–4 | fixed: 4 sink tokens + rolling window, positions re-based *within cache* | nothing at inference — and that is the point (below) | Llama-2/MPT/Falcon/Pythia to 4M+ tokens, no fine-tuning; PPL 5158→5.40 on PG19 when sinks retained |

Three training mechanisms, mapped to our three failures:

- **Concentrate** (fixes dilution): NSA and MoBA are trained with the sparse mask
  in the loop from (or near) initialization, so any mass the selector cannot reach
  is mass the loss punishes every step. NSA §2.2 names the plug-in pathology
  directly — "applying sparsity post-hoc forces models to deviate from their
  pretrained optimization trajectory" — and §6.1 reports that both heuristic
  (Quest-style min-max) selection *and* KL-auxiliary selection trained post-hoc
  gave inferior loss to native NSA on a 3B model. MoBA's hybrid result is the same
  lesson softened: pure-MoBA trailing loss is worse, 90/10 hybrid recovers it.
- **Advertise** (fixes selector blindness): NSA's selector scores come from a
  *learned* compressor whose only job is to make block mass predictable from
  `q·K̃_cmp`; DSA/CSA go further with a separate indexer series trained by KL
  against the dense distribution. A single hot token stops being invisible
  because the scorer is trained to spike on it (ReLU indexer) or the compressor
  is trained to represent it. Mean-pooling becomes adequate in MoBA only because
  q/k are trained so that the mean key is a faithful advertisement.
- **Calibrate** (fixes scale mismatch): NSA isolates branches (separate softmax +
  learned gates); V4 puts window+compressed in one softmax but with RMSNorm, sink
  and a compressor trained end-to-end. Our §5.2 hybrid failure (relerr >2) is
  exactly the uncalibrated joint softmax; neither plug-in arm has a calibration
  parameter to learn.

**StreamingLLM is the exception that proves the rule.** Plug-in works there
because the pattern to preserve — attention sink on initial tokens — was already
learned during ordinary dense pretraining (4 initial tokens suffice, 1–2 do not,
§4.4), and positions are re-based to the cache. It *conserves* an existing
pattern; it creates no new retrieval. Its own limit confirms this: StreamEval
accuracy falls to 0% once query–answer distance exceeds the cache (App. C), and
larger caches do not consistently lower PPL (§4.4) — the model never learned to
use distant context, so keeping it cached does not teach it. Analogue for us:
plug-in sparsity is legitimate only where measurement shows the trained pattern
already exists (layer 11 concentration — but there our scorer misses it, i.e.
even the *conserved* pattern needs a spike-sensitive scorer we do not have).

## 3. Spec sheet — decisive needle experiment (≤1 GPU-h, pre-registered)

Question: does the *identical* mean-pooled gate acquire a usable selector when
trained from scratch, on a checkpoint where plug-in demonstrably fails?

| item | spec (DECISION unless noted) |
|---|---|
| HW / wall | 1 GPU, ≥16 GB, BF16 (this host: RTX 5070 Ti ×2 present). Hard wall 60 min total: 5 cal + 20 + 20 train + 10 eval + 5 buffer. Abort at 55 min, report partial with token counts |
| Model | 6 layers, d=512, 8 q-heads / 2 kv-heads, head_dim 64, RoPE, tied vocab 32768 → 35.7M params (**ARITHMETIC**: 6×12·512² non-emb = 18.9M + 16.8M tied table; script §7). Seq 4096 for train *and* eval — trained range = eval range, so RoPE extrapolation cannot confound the selector question (contrast `GQA-SHARP.md` §5) |
| Arm A (dense twin) | full causal attention, from scratch, seed 1 |
| Arm B (sparse scratch) | MoBA-lite identical gate to plug-in test: block 64, `s_i=⟨q,meanpool(k_i)⟩`, current block + last-256 window always kept, top-2 distant blocks → scan ≤(256+128)/4096 = 9.4%. Zero extra params (MoBA eq. 6 form). Same init/data order/optimizer as A |
| Arm C (plug-in) | A evaluated with B's exact mask/scorer, zero sparse training. This is the local-failure replica at micro scale |
| Optional Arm E (only if A–C eval done ≤50 min) | freeze A, train ReLU lightning indexer by KL warm-up (DSA recipe scaled: lr 1e-3, ≤5 min), core q/k/v frozen. Separates "scorer needs training" (E≈B) from "geometry needs training" (E≈C) |
| Train tokens/time | Each arm time-boxed 20 min wall; comparison at *matched tokens* = min(tokens completed by slower arm), faster arm truncated in analysis (wall also reported). Expected 14/28/56M tokens @ effective 5/10/20 TFLOP/s (**ARITHMETIC**, ~214 MFLOP/token incl. tied head). Phase-0 calibration: 20 steps/arm, pick batch 32×4096 (131k tok/step) or 16×4096 if OOM/slow |
| Data | 7/8 real stream (`train.bin` segment at offset 300M tokens, disjoint from GQA-SHARP's 200M segment), 1/8 needle-augmented: passkey (4 digits) planted at uniform 5–95% depth, query at end, answer-token loss weight ×5 on top of LM loss. 4 train templates; eval uses unseen template T5 + real-document needles (fact sentence inserted in held-out real text). Needle pressure is disclosed as a confound: without it, ~30M tokens of LM loss may never reward long retrieval (MoBA trailing-loss lesson) |
| Optimizer | AdamW lr 3e-4 cosine to 10%, warmup 20 steps, wd 0.1, clip 1.0, both arms identical |
| Eval needles | 40 held-out: 5 depths × 8 reps, exact 4-digit match (chance ~1e-4). Report template-T5 and real-doc subsets separately; verdict needs both (B within 4 needles on each) |
| Eval mass (per layer/head) | capture q at answer position + all k/v, run `verify/sparse_mass_oracle.py` (§5): mass, oracle mass, selector/oracle ratio, participation `1/Σp²`, relerr vs same-arm full attention, scan. Also 2×2 cross: {A,B} × {mean gate, oracle} |
| Counters (hard gate) | selected-block count, current-block-hit count, top-2 margin — all must be >0 and growing, else run invalid (flag-on ⇒ counter-grew rule). Missing counter = abort, not PASS |
| Pre-registered verdict | **PASS-THESIS** iff all: (i) C ≤ A−8 needles (plug-in hurts at micro scale); (ii) B ≥ C+8 and B ≥ A−4; (iii) median-head mass@≤9.4%: B−C ≥ 0.20 and selector/oracle ≥0.90 in ≥half of B's heads. **INCONCLUSIVE** if (i) fails (task too easy — selector already adequate; do not scale claims). **FAIL→indexer** if B≈C≪A → next test is Arm-E-style learned indexer, not larger top-k. **FAIL→abandon selection** if oracle_B <0.90 median → mass intrinsically diffuse even trained → HCA-dense/KDA carry |

Why this is decisive within budget: the gate formula, block size, scan budget and
init are held fixed; only the training regime varies (A→C is plug-in, B is native).
The 2×2 cross-eval decomposes any B gain into scorer-advertisement (selector/oracle
ratio) vs geometry concentration (oracle_B vs oracle_A). A null result is
informative either way (§6), unlike another plug-in selector search.

Known limits (stated upfront): 20 min/arm trains a *mechanism*, not a language
model — real-text BPB will be poor in both arms and is not a gate; needle templates
can teach shortcutting (mitigated by T5/real-doc subsets, not eliminated); MoBA's
production caveat (prefill-only at 8B) and NSA's 270B-token scale mean a micro PASS
proves learnability, not production parity.

## 4. (reserved — see §3 spec; §5 below is the invariant/checker)

## 5. Lean-candidate mass-capture invariant + verify/ oracle checker

### 5.1 Lean candidate (statement only — NOT compiled, NOT proved; candidate for formalization)

```lean
-- Candidate invariant for sparse selection. Empirical checker (§5.2) is the
-- executable counterpart; this states what "selector captures the mass" means.
import Mathlib.Data.Finset.Card
import Mathlib.Analysis.Normed.Field.Basic

-- Softmax weights over a causal past of length T.
structure CausalWeights (T : ℕ) where
  p : Fin T → ℝ
  nonneg : ∀ i, 0 ≤ p i
  total : ∑ i, p i = 1

-- Mass captured by a selected set S (window ∪ chosen blocks).
def capturedMass {T : ℕ} (w : CausalWeights T) (S : Finset (Fin T)) : ℝ :=
  ∑ i ∈ S, w.p i

-- Oracle set: top-m blocks by true mass. Optimality among equal-cardinality sets
-- is the exchange argument the checker relies on (candidate lemma).
theorem oracle_optimal {T m : ℕ} (w : CausalWeights T) (B : ℕ)
    (oracle S : Finset (Fin T))
    (hcard : S.card = oracle.card) :
    capturedMass w S ≤ capturedMass w oracle := by
  sorry -- CANDIDATE: prove by block-mass exchange; not yet formalized

-- The deployable gate (same numbers as GQA-SHARP): a non-oracle selector passes
-- iff it captures ≥1−ε of mass at scan ≤10% with relerr ≤δ. Causality side
-- condition: every selected index precedes the query position.
theorem sparse_gate {T : ℕ} (w : CausalWeights T) (S : Finset (Fin T))
    (ε δ scan : ℝ) (hscan : (S.card : ℝ) ≤ scan * T)
    (hmass : 1 - ε ≤ capturedMass w S) :
    capturedMass w S ≥ 1 - ε ∧ (S.card : ℝ) ≤ scan * T :=
  ⟨hmass, hscan⟩
```

The load-bearing content is not the trivial last theorem: it is (a) `oracle_optimal`
— the ceiling every selector claim in §1/§3 is measured against — and (b) the
causality side condition (selected block end ≤ query position, cf.
`CONTEXT-CSA-HCA.md` §6 invariant), which the checker enforces by construction
(query at last position, all keys past). Formalizing `oracle_optimal` for
block-partitioned sets is the proposed Lean task; until then the checker below is
the authority.

### 5.2 verify/ oracle checker (implemented and self-tested for this note)

`verify/sparse_mass_oracle.py` (new, this repo): given captured `q[H,d]`,
`k,v[H,T,d]` at a needle-query position, computes fp64 full softmax, mean/oracle
selector mass, relerr vs full attention, and scan; applies the §1 gate per head
(worst-head), exit 2 on failure. Anchors are analytic, per project rule that
numerics are checked against an external formula, not a golden hash of our runs:

```
train/.venv/bin/python verify/sparse_mass_oracle.py --selftest   # exit 0, §7
train/.venv/bin/python verify/sparse_mass_oracle.py --npz needle_qkv.npz \
    --window 256 --m 2 --block 64 --selector mean --out mass.json  # exit 2 if gate fails
```

Selftest anchors MEASURED this session: uniform probs ⇒ mass == scan exactly
(0.25 == 0.25, and relerr 1.254 >1 — renormalised subset farther than zero vector,
reproducing the `INFINITE-CONTEXT.md` §5 dissociation analytically); single hot
key ⇒ oracle mass 0.9986 > 0.99. The experiment harness (§3) writes one npz per
(arm, layer, needle query) and the checker aggregates worst-head gates; a PASS
claim requires checker exit 0 output in the run log, not harness self-report.

## 6. If it fails — decision tree (no second plug-in search)

- **B ≈ C ≪ A** (mean gate cannot learn to advertise in budget): Arm E (KL indexer)
  is the next decisive test — DSA exists precisely because mean-pool scoring is
  not learnable enough; do not raise top-k to compensate (changes scan budget,
  hides the mechanism).
- **oracle_B < 0.90** (trained mass still diffuse): selection is the wrong
  primitive for LM-distributed mass; ship HCA-dense latents (layers 2/5/8 plan in
  `CONTEXT-CSA-HCA.md` §2) + KDA gist, keep exact retrieval only where a head is
  measurably spike-concentrated (layer-11 pattern).
- **C ≈ A** (plug-in already fine at micro scale): the micro task does not
  reproduce the local failure — inconclusive, redesign needle difficulty
  (longer distractor mass, smaller scan) before any scale-up claim. Our 131k
  plug-in result stands regardless.
- Either way: no plug-in sparse layer ships on a dense checkpoint. Re-enable
  condition remains the `GQA-SHARP.md` gate (≥3/4 layers, mass ≥0.99, relerr
  ≤0.01 @≤10% scan) on a *sparse-trained* checkpoint (TODO-IDEAL-350 D19/D20).

## 7. Commands, artifacts, sources

Budget arithmetic (this session, `python3 -c`): 6L/d512 non-emb 18.9M + tied
32768×512 = 35.7M params; at 5/10/20 TFLOP/s effective ≈ 11.7k/23.4k/46.7k tok/s
⇒ 14M/28M/56M tokens per 20-min arm. Host GPUs: 2× RTX 5070 Ti (`nvidia-smi -L`).

```
train/.venv/bin/python verify/sparse_mass_oracle.py --selftest   # MEASURED exit 0 (uniform mass==scan 0.25; one-hot oracle 0.9986)
```

Artifacts: `verify/sparse_mass_oracle.py` (new), this file (new). No `src/` edits,
no training run, nothing committed.

Primary sources: NSA arXiv:2502.11089 (§2.2 plug-in pathology, §3.2–3.3 branches/
gates, §4.1 270B setup, §6.1 post-hoc failures); MoBA arXiv:2502.13189 (§2.2 eq. 6
gate, §3.1 scaling, §3.2 hybrids, §3.3 8B RULER 0.7818/0.7849 + prefill-only caveat);
StreamingLLM arXiv:2309.17453 (§3.2 cache re-basing, §4.4 four sinks, App. C 0%
beyond cache); DeepSeek-V3.2 arXiv:2512.02556 §2.1.1 (DSA two-stage KL recipe);
DeepSeek-V4 arXiv:2606.19348 §2.3/§4.2.1 via `CONTEXT-CSA-HCA.md` §1. Local:
`GQA-SHARP.md` §0–5, `CONTEXT-CSA-HCA.md` §1–2/§5–6, `INFINITE-CONTEXT.md` §5,
`TECHNOLOGIES.md` §4/§9/recipe, `FRONTIER-IDEAS.md` §5–6, `TODO-IDEAL-350.md` D19–D20.

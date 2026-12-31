# RESEARCH50 — Ternary-native at scale vs our hybrid (2026-12-13)

Primaries: Ma et al. BitNet b1.58, arXiv:2402.17764 (100B-token ladder
700M/1.3B/3B/3.9B, RedPajama); Ma et al. BitNet b1.58 2B4T, arXiv:2504.12285
(2B params, 4T tokens, open weights); Wen et al. TernGrad, arXiv:1705.07878;
Ouyang et al. low-bit scaling laws, arXiv:2411.17691 (1500+ GPTQ checkpoints,
Pythia 160M-12B). Local anchors: `CHEAP-SAME-QUALITY.md` (193M checkpoint,
measured), `TECHNOLOGIES.md` §6, `model/quant.py`. Every projected number
below is labelled ESTIMATE; measured local rows are cited as MEASURED.

## Correction to the brief's premise

Our case is **not** late QAT bolt-on and not post-hoc quantization.
`weight_qat="ternary_native"` with `hi_precision_blocks=1`
(`configs/sft_posttrain_full.toml:31-33`): blocks 1-11 read
`scale * ternary_codes(shadow)` from step 0 (`src/dormouse_train/model/quant.py:3-7,203-216`),
and the bf16 shadow scores 16.602 BPB vs native 1.042 — the shadow is not a
function (MEASURED, CHEAP §World check). What we *are* is a **hybrid bolt-on
architecturally**: a dense-designed 12-block stack (KDA/KDA/GQA,
`attn_pattern` :28) whose `nn.Linear`s are class-swapped after construction
(`quant.py:19-23`), block 0 dense, embeddings/norms/biases/conv weights never
quantized (MEASURED scope, CHEAP §Protocol), activations not BitNet-style A8,
and a dense-inherited LR schedule. BitNet-native means the architecture,
quantizers, and training recipe are co-designed for ternary. That bundle —
not "ternary yes/no" — is the open question here. CHEAP §5 already proved
the post-hoc version of the question is closed: ternary export of *this*
checkpoint is Δ=0 because it was trained that way, and every post-hoc
alternative is dominated or NO-GO.

## Bold thesis

**Tier 1 (the claim): going fully ternary-native is worth it only as a
bundle, and only at ≥1.3B with ≥20 tok/param. At 193M the bundle buys
stability headroom we currently refuse to spend (higher peak LR, wd
cooldown) and removes the block-0 crutch whose removal is impossible
post-hoc (MEASURED: post-hoc ternary on block 0 costs +1.586 BPB, CHEAP §1).
The dense-designed hybrid we ship leaves both dividends uncollected: we pay
native training cost for a dense architecture's quality ceiling.
ESTIMATE: full-native ΔBPB vs dense twin at same size+tokens shrinks from
+0.02..+0.05 at 193-700M to ≈0.00±0.01 at ≥3B — but only under co-designed
A8 activations + subLN + no-bias + ReLU²-class FFN + native LR recipe.
Ternary weights alone, transplanted into our current block design, are
projected ESTIMATE ΔBPB +0.03..+0.08 at 193M (unmeasurable locally: no dense
twin exists, CHEAP §5), i.e. the transplant is the worst of both.** 

Falsifier: if the decisive experiment below shows full-native arm C at 1x LR
loses >+0.05 BPB to the dense twin at 193M *and* the 3B extrapolation in
2402.17764 does not replicate at 1.3B, the thesis is dead and we keep the
hybrid. BitNet's own ladder supports the size-dependence: perplexity gap
(ternary − FP16, nats/token) +0.0429 @700M, +0.0035 @1.3B, −0.0130 @3B at
fixed 100B tokens (2402.17764 Table 1) — converted at our gate divisor
(bytes/token 3.63578): ΔBPB +0.0170 / +0.0014 / −0.0052 (arithmetic, this
report). Parity "starting from 3B" is their claim at *fixed tokens*, i.e.
falling tok/param (143 → 33 tok/p). The 2B4T report then shows the other
regime: 2B params at 2000 tok/p reaches average benchmark 54.19 vs Qwen2.5-1.5B
55.23 (18T tokens, distilled) with 0.4 GB non-embedding memory vs 2.6 GB —
near-parity bought with extreme token overtraining (2504.12285 Table 1).

## What actually changes architecturally (spec sheet)

| axis | BitNet b1.58 (2402) / 2B4T (2504) | ours today (measured config/code) | change required for native |
|---|---|---|---|
| Weights | every Linear ternary `{-1,0,+1}`, absmean `γ=mean\|W\|` per matrix, scale=γ (deterministic) | blocks 1-11 ternary, block 0 dense; learnable per-matrix scale RMS-init, threshold detached `mean\|w\|` (`quant.py:104-150`) | ternarize block 0 from step 0; decide scale: keep learnable scalar (ours) vs γ — ours already deviates, untested at scale |
| Threshold | absmean (boundary 0.798σ on Gaussian) | absmean default; `gaussian` mode implemented (0.612σ boundary, 1.225σ level), +1.5 dB SQNR on our matrices (`quant.py:82-83`); local MEASURED small-scale: MSE-optimal ternary 6.45 dB vs absmean 5.03 dB, Lloyd bound 6.53 (TECHNOLOGIES §6) | gaussian boundary is a free +1.4 dB SQNR candidate precisely because our scale is learnable and decoupled — BitNet cannot use it, its scale *is* γ |
| Activations | A8 absmax per-token into every BitLinear; kernel is W1.58A8 int8-add | no A8 path in `quant.py` read; `lowbit_mode="nvfp4"` + `activation_store="bf16"` | add per-token absmax A8 quantizer on BitLinear inputs (dynamic per token, composes with scan code-cache: weight codes cached, act scales not) |
| Norm placement | 2B4T: subLN before BitLinear, "enhance training stability in quantized regimes" (§2) | norm-before-block inherited from dense design; no subLN in quant path | subLN immediately pre-BitLinear |
| FFN | 2402 SwiGLU → 2B4T squared-ReLU (sparsity in 1-bit context) | unchanged dense FFN | ReLU² candidate; untested with our TSCT/KDA mix — bundle arm only |
| Biases | removed everywhere (LLaMA-alike) | biases exist, never quantized (CHEAP scope) | remove from ternarized Linears |
| Embed/head | embedding stays FP16 (memory share shrinks with size); non-emb memory is the headline metric | factored embed (rank 128) + tied head outside blocks, never swapped (`quant.py:22-23`) — already BitNet-aligned | none; keep |
| LR / stability | 2B4T claim: 1-bit trains *more* stably → higher peak LR stage 1, wd cosine peaking 0.1, then abrupt mid-run decay + wd=0 cooldown on curated data; SFT: sum-loss, larger LR, more epochs (§3) | dense-inherited cosine, grad_clip 1.0; SFT lr 3e-6 | adopt two-stage recipe verbatim as experiment arm D; this is the uncollected dividend |
| Tokens | 100B fixed ladder (2402); 4T @2B = 2000 tok/p (2B4T) | pretrain runs far below both regimes | budget ≥20 tok/p minimum; parity claims at 2000 tok/p do not transfer |
| Shadow/optimizer | master bf16 weights released "for training only" (2504 abstract) | fp32 shadow per `quant.py:4-5`, but SFT config sets `shadow_dtype="bf16"` (:82) — must not leak into pretrain arms | fp32 shadow in all native arms; bf16 shadow at lr 3e-6 quantizes updates |

Local MEASURED support for native-from-scratch at equal file+tokens:
ternary beat FP4 by 0.12 BPB (1.3423 vs 1.4648) at small scale because 2 bits
buy ~2x parameters (TECHNOLOGIES §6). That is a *file-size* argument, not a
same-params argument — BitNet's parity claims are same-params+same-tokens.
Both can be true; do not conflate them in projections.

## TernGrad: relevant warning, wrong tool (for now)

TernGrad (1705.07878) ternarizes **gradients**, not weights, to cut
data-parallel communication 16-20x: `g̃ = s·sign(g)◦b`, `s=max|g|` shared
across workers, `b_k ~ Bernoulli(|g_k|/s)` — unbiased (`E[g̃]=g`) with a
stronger gradient bound than SGD (Assumption 3), requiring layer-wise
scalers + clipping at 2.5σ (without clipping AlexNet loses 3% top-1;
71.3% of fc6 gradients ternarize to zero), lower dropout, less weight
decay, and FP last layer. Stacking this on our STE shadow adds *variance*
on top of STE *bias* — two different error mechanisms, opposite LR advice
(ternGrad ⇒ clip + calm down; BitNet ⇒ LR up). Verdict: do not stack.
TernGrad becomes relevant only if/when training is communication-bound
multi-node; single-node it solves a problem we do not have. It is cited
here because its convergence condition (bounded `max|g|·‖g‖₁`) is the
correct mental model for why STE-shadow updates at 1.58 bits need the
subLN/A8 treatment instead: uncontrolled activation outliers blow up both.

## Why PTQ evidence must not be extrapolated (QiD)

Ouyang et al. (2411.17691): post-training quantization degradation ΔqLoss
**grows with training tokens and shrinks with model size**, worsening at
lower bits; 1500+ Pythia GPTQ checkpoints, 2-4 bit. Low-bit PTQ "favors
undertrained LLMs" and by their scaling law becomes undesirable for fully
trained (toward 100T-token) models. Two consequences: (1) every PTQ
ternary number (including our own post-hoc block-0 catastrophe, +1.586
BPB) overstates the native penalty for a *trained-wrong* model and says
nothing about a native one; (2) symmetrically, BitNet-style parity at
100B tokens may degrade as tok/param rises toward 2B4T's 2000 — the 2B4T
result suggests it does not collapse, but that is one point, one lab, no
dense twin at 4T tokens. Native training is the only known hedge against
QiD growth, which is the deepest reason "ternary from layer 0" ≠ "ternary
export at the end".

## BPB-at-size projections (all ESTIMATE except anchor)

Anchor MEASURED: 193M hybrid native = 1.042 BPB, CHEAP subset protocol
(batches=4×4×1024, gate stream, bytes/token 3.63578). Absolute projections
assume loss ∝ N^−α, α∈[0.03,0.09], tok/p ≥20 held; they inherit the anchor's
SFT-corpus caveat and are scenario bands, not predictions. Δ columns are vs
a same-size same-tokens dense twin.

| size | abs BPB ESTIMATE (α .03/.06/.09) | Δ vs dense, full-native bundle ESTIMATE | Δ vs dense, weight-transplant only ESTIMATE | file ESTIMATE (repo-policy / arith) | tok @20/p |
|---|---:|---:|---:|---:|---:|
| 193M | 1.042 (anchor, measured) | +0.02..+0.05 | +0.03..+0.08 | 51 / 87 MB | 4B |
| 700M | 1.003 / 0.965 / 0.928 | +0.01..+0.03 (BitNet-converted +0.017) | +0.02..+0.05 | ~185 / ~315 MB | 14B |
| 1.3B | 0.984 / 0.929 / 0.878 | 0.00..+0.02 (BitNet-converted +0.001) | +0.01..+0.04 | ~343 / ~585 MB | 26B |
| 3B | 0.960 / 0.884 / 0.814 | −0.01..+0.01 (BitNet-converted −0.005) | +0.01..+0.03 | ~791 MB / ~1.35 GB | 60B |
| 7B | 0.936 / 0.840 / 0.754 | −0.01..+0.01, unproven past 3B | +0.00..+0.03 | ~1.85 GB / ~3.15 GB | 140B |

Reading: the export-size advantage is real at every size (repo policy
2.0625 bpp ⇒ 7.6x vs bf16_eff at 193M, MEASURED in CHEAP). The quality
advantage of the *bundle* over the *transplant* is the ESTIMATE gap in
columns 3-4, and it is exactly what the experiment below must measure —
no primary measures bare transplant into a KDA/GQA dense-designed stack.

## Decisive stability experiment: TERNARY-NATIVE-DECIDE

Two stages. Stage A decides the recipe at 193M; Stage B (1.3B) runs only
if A passes. Pre-registered thresholds; no threshold edits after launch.

**Stage A** — shape = current 193M config; fresh init (not SFT ckpt);
data order + seed identical across arms; D = 2B tokens pretrain stream;
fp32 shadow everywhere (`shadow_dtype` bf16 forbidden); journal per step:
loss, grad-norm, STE-backward count (`take_ste_backward`, must be >0 —
local standing rule), code-flip rate per 1k steps, zero-fraction, scale
values, act absmax pre-A8. Gate-width BPB (batches=8) every 250 steps and
paired at end.

| arm | definition |
|---|---|
| A dense twin | same shape, no ternarization (the twin CHEAP lacks) |
| B hybrid (ship) | current: blocks 1-11, block0 dense, learnable scale, absmean, dense recipe |
| C full-native | all blocks incl. 0 ternary; A8 absmax/token; subLN pre-BitLinear; no biases in ternarized Linears; absmean; dense recipe at A's LR |
| D native recipe | C + 2B4T recipe: peak LR 3× A-optimal, wd cosine→0.1 stage 1, abrupt decay at 50% tokens, wd=0 cooldown |
| C@3x, D@3x | LR-ladder probes: C and D also at 3× A-optimal peak |

6 runs × 2 seeds for C/D spike counting (A/B 1 seed suffices as reference).
Spike = loss > rolling-median(100 steps) + 0.5 nat, unrecovered within
500 steps. ESTIMATE cost: 6·N·D ≈ 2.3e18 FLOPs/run-arm-seed at N=193M,
D=2B — wall time to be measured, not asserted.

**PASS (adopt bundle, fund Stage B)** iff all of: C@1x ΔBPB vs A ≤ +0.02;
D final ΔBPB vs A ≤ +0.02; zero divergences in C/D at 3x across 2 seeds;
code-flip rate decayed >10x from step 1k to end (codes settling, not
churning); train tok/s ≥ 0.8× A.
**FAIL (keep hybrid, close line)** iff C@1x ΔBPB > +0.05, or block-0-included
C diverges in ≥1 of 2 seeds at 1x LR.
**Inconclusive** iff A itself spikes/diverges — fix A's recipe first; do
not read ternary into a broken baseline (standing negative-results rule).

**Stage B** — 1.3B, D=26B tokens (20 tok/p), arms A vs D only.
**PASS** iff ΔBPB(D−A) ≤ +0.01 at gate width. This is the BitNet parity
point (2402: +0.001 converted) and the cheapest size at which the thesis
is falsifiable. Follow-up ablations (gaussian threshold; ReLU²; learnable
vs γ scale) only after B passes — bundle first, attribution second.

## Spec sheet (proposed ternary-native dormouse, if DECIDE passes)

| item | spec |
|---|---|
| weights | all block Linears `{-1,0,+1}`, per-matrix; threshold gaussian 0.612σ (arm-tested vs absmean); learnable scale, RMS-init, fp32 shadow |
| activations | A8 absmax per-token at every ternarized Linear; bf16 residual stream between blocks |
| norms | subLN immediately before each BitLinear; RMSNorm elsewhere unchanged |
| FFN | keep current FFN in v1 (ReLU² is v2 ablation — do not bundle two unknowns into the scaling run) |
| never ternarized | factored embedding + tied head, norms, biases removed not quantized, KDA conv/state (recurrence carries precision; conv in scan is sequential state, not a Linear) |
| recipe | peak LR 3× dense-optimal, wd cosine→0.1 → 0 at mid-run cooldown, cosine decay, grad_clip 1.0 retained |
| tokens | ≥20 tok/p floor; budget parity claims only against this floor, never import 2000 tok/p results |
| export | packed 2-bit codes + fp16 scales; block-0 included — the +1.586 BPB post-hoc number is the cautionary tale, not a constraint |
| kill criteria | DECIDE-A FAIL, or Stage-B Δ > +0.01, or code-churn not decaying |

## Risks / unknowns

1. No primary ternarizes a KDA/scan hybrid; conv-state interaction with
   A8/subLN is unmeasured anywhere. Stage A is precisely this probe.
2. 2B4T is a single-lab, no-dense-twin-at-4T result; its "more stable ⇒
   higher LR" claim is asserted from one run, no LR ladder published.
   Hence DECIDE's ladder.
3. Learnable scale vs BitNet's deterministic γ: our deviation, no primary
   evidence at scale either way; scale drift is a Stage-A journal metric.
4. Absolute BPB bands inherit a SFT-checkpoint anchor on a subset protocol
   (batches=4); only paired Δ at gate width (batches=8) is decision-grade.
5. `lowbit_mode="nvfp4"` coexists with ternary weights in the ship config;
   the native spec above supersedes it for ternarized Linears — do not run
   both quantizers stacked without an arm for it.

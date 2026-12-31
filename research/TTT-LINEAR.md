# TTT-Linear prototype: paper facts, synthetic recall test, Dormouse integration

Date: 2026-12-12. Device: **CPU only** (`CUDA_VISIBLE_DEVICES=`, 10 threads).
GPU check this session: both cards at 100% utilisation with 6.3 GiB (GPU0) and
5.7 GiB (GPU1) used — neither meets the idle bar (<2 GiB others), so no GPU use.
Files: `tools/ttt_proto.py` (new), this doc (new). No `src/` edits, no commit.
Run: `tools/ttt_proto.py --steps 400 --seeds 0 --batch 32 --pairs 192
--lengths 4096,16384,32768 --eval-seqs 96` (log `/tmp/opencode/ttt_run.log`).

Labels: **VERIFIED** = read on arXiv HTML v4 pages this session (section cites);
**ABSTRACT** = abstract page only; **SUMMARY** = my synthesis/inference, not a
paper number. Paper: Sun et al., arXiv:2407.04620, v1 5 Jul 2024, v4 31 Aug 2025
(experiments all from v1).

## 1. Paper facts

**Mechanism (VERIFIED §2.1–2.5, §2.7).** Hidden state = fast weights `W` of an
inner model `f`. Learnable views `θK, θV, θQ` define a multi-view reconstruction
loss `ℓ(W;x) = || f(θK x; W) − θV x ||²` (Eq. 4); update
`W_t = W_{t−1} − η ∇ℓ(W_{t−1}; x_t)` (Eq. 2/6); output `z_t = f(θQ x_t; W_t)`
(post-update, Eq. 5). TTT-Linear: `f_lin(x) = Wx` (square); TTT-MLP uses a
2-layer GELU MLP (hidden 4×). Production form adds `f(x) = x + LN(f_res(x))`
(LayerNorm + residual inside `f`, §2.7) and a **learnable init** `W0 = θ_init`
(shared across sequences, §2.7: "significantly improves training stability").
Inner lr is learned per token: `η(x) = η_base · σ(θ_lr·x)`, `η_base = 1`
(TTT-Linear) / `0.1` (TTT-MLP); chosen as largest stable value from
{0.01, 0.1, 1, 10} (Appendix C, VERIFIED). Outer loop trains everything else
(θK/θQ/θV, θ_init, θ_lr, backbone) by next-token loss — gradients flow through
the inner GD steps (meta-learning/second-order, §2.2).
**Mini-batch TTT (§2.4, VERIFIED):** within a chunk of `b=16` tokens (all paper
experiments), gradients are taken at the chunk-start `W`, so the `b` grads
compute in parallel; `b=1` is online GD, `b=T` is batch GD. Smaller `b` →
better perplexity (Fig. 7 ablation, VERIFIED text). **Dual form (§2.5, Eq. 7–8,
VERIFIED):** chunk outputs and `W_b` are computed by matmuls
(`Z = W0 X − 2η (W0 X − X)·mask(XᵀX)`, `W_b = W0 − 2η (W0X−X)Xᵀ` in the
θ=I simplification) without materialising `G_t`/`W_t`; output-equivalent to the
chunk-frozen-grad primal. Cost: primal chunk `O(b·d²)` sequential outer products
vs dual `O(b·d² + b²·d)` matmuls; >5× faster wall-clock in their JAX/TPU build
(VERIFIED §2.5). Decode uses primal form, train/prefill dual form (§3.3).
**Equivalence (VERIFIED Theorem 1, §2.6):** TTT-Linear with **batch GD**,
η=1/2, W0=0 is *exactly* linear attention. Their Table 1 ablation (125M, Pile,
VERIFIED text, §2.6/§2.7): starting from that linear-attention equivalent,
mini-batch GD (b=2048→16) is the biggest gain "by a large margin", LN+residual
in `f` is second, learnable `W0` slightly hurts in isolation but later rows
"cannot train stably without it". Final TTT-Linear Pile ppl 11.09 at b=16
(VERIFIED §2.4 Fig. 7 caption). Backbone in paper experiments: Mamba backbone
(short convs) beats Transformer backbone for both TTT variants (§2.7, §3.1,
VERIFIED); TTT-MLP(T) ≈ TTT-MLP(M) only at 1.3B.

**Reported results (VERIFIED text; exact ppl values are figure-only).**
125M–1.3B, matched training FLOPs to Mamba-1.4B for the long-context figure
(Appendix C). Short context (Pile, §3.1): at 2k tokens TTT-Linear(M), Mamba and
Transformer overlap; at 8k both TTT variants are "significantly better than
Mamba" while Transformer has best ppl per param but is not FLOP-competitive.
Long context (Books, §3.2): contexts 1k–32k; at 32k TTT-Linear(M) and
TTT-MLP(M) beat Mamba; abstract (VERIFIED): TTT-Linear/MLP "keep reducing
perplexity by conditioning on more tokens, while Mamba cannot after 16k
context" (Fig. 2 right, includes a finetuned-Transformer baseline with 2.8×
inference FLOPs). **RetNet is not a baseline anywhere in the paper** (VERIFIED
by section/table inventory: baselines are Transformer and Mamba only;
linear attention appears only via Theorem 1/Table 1) — any "vs RetNet" number
would be SUMMARY, and none is claimed here.

**Costs / failure modes (VERIFIED).** (i) Wall-clock: even with dual form +
mini-batching, "such instantiations can still require substantial wall-clock
time" (§1 limitations); GPU inference kernels only — no GPU training kernel
written, TPU training numbers quoted (Transformer 0.30 s/iter vs TTT-Linear
0.27 s/iter at 2k on v5e-256, §3.3). (ii) Inner-loop lr must be tuned to the
largest stable value; TTT-MLP needs 10% inner warmup (Appendix C). (iii)
TTT-MLP "still faces challenges in memory I/O" (abstract); decode-time primal
form is sequential per token. (iv) Authors note TTT-Linear is close kin to
DeltaNet/Mamba-2/Gated DeltaNet matrix-state RNNs (§1, VERIFIED) — the
framework contribution is arbitrary inner models, and equivalence shows the
linear+GD choice sits on the same family tree as delta rules.

Proto simplifications vs paper (all labelled in `tools/ttt_proto.py` docstring):
single head D=128; no LN+residual inside `f` (dual stays exact §2.5 algebra);
unit-normalised views k/q/v (scale control in place of LN; sum-scale inner
loss so η_base=1 gives an O(1) write); no short-conv backbone (pair-token
format); read-only query probe; gated baseline is a *scalar-gate, k-normalised,
sequential* delta rule (production KDA has per-head decay, short conv, output
gate/norm, chunkwise WY — none modelled).

## 2. Prototype design (pre-declared gates)

Task: per-sequence random bijection σ over 192 keys→values; stream of
(k_i, σ(k_i)) pairs, k_i iid (repeats overwrite consistently); one pair =
2 LM tokens. Train 192 pairs/seq (384 tokens), batch 32, 400 steps, query loss
on 16 sampled present keys + 0.1 pair-position aux CE. Eval recall@1 over ALL
present keys after 4k/16k/32k-token streams (96 seqs), gap-stratified.
Arms, matched state 128×128 fp32 = 16384 floats = 65536 B:
`ttt` dual-form training (b=16), sequential-form inference compared;
`lin` fixed decay α=0.999; `gated` simplified gated delta (α_t, β_t scalar
gates). Params (printed by run, first seed): see §3 table note.
Gates: **G1** TTT − gated ≥ +0.10 @16k and ≥ +0.15 @32k recall@1;
**G2** dual-vs-sequential TTT rel err ≤ 1e-3; **G3** ms/token @32k measured.
Diagnostics: least-squares oracle state per arm (same trained views/head),
TTT inner-loss/‖W‖/η traces, gap buckets, online-vs-minibatch divergence.
Geometry smoke (measured, pre-run): K=256/D=64 puts every arm at chance even
with oracle projections (LS readout below argmax noise floor) → K=192/D=128.

## 3. Results (MEASURED, full run, seed 0, CPU)

Recall@1 over all present keys (n≈18.4k queries/length; chance 0.005):

| arm | 4k tokens | 16k | 32k | LS-oracle bound @32k (own views) | params | state |
|---|---|---|---|---|---|---|
| ttt (dual train) | 0.7256 | 0.6185 | 0.6137 | 0.7448 | 188,865 | 128² fp32 = 64 KiB |
| lin (α=0.999 fixed) | 0.9322 | 0.9544 | 0.9555 | 0.9544 | 188,608 | 128² fp32 = 64 KiB |
| gated (simplified KDA-like) | 0.7218 | 0.6267 | 0.6198 | 0.7057 | 189,122 | 128² fp32 = 64 KiB |

Param spread ≤514 (0.27%, gate/init vectors); state identical by construction.
Gap buckets (pairs since last occurrence): gap≤512 — ttt 0.654 / lin 0.974 /
gated 0.662 @32k; 512<gap≤2048 — ttt 0.079 / lin 0.715 / gated 0.065.

Gates: **G1 FAIL** (TTT−gated = −0.0082 @16k vs need +0.10; −0.0062 @32k vs
+0.15). **G2 PASS** (dual-vs-sequential query rel err 5.0e-07, pair outputs
4.6e-07; need ≤1e-3). G3 cost @32k, batch 1, CPU sequential ms/token:
ttt 0.068, lin 0.047, gated 0.107; ttt dual/prefill 0.012 (5.9× its own
sequential form). Python-loop overhead dominates batch-1 costs; ordering is
the signal, not absolute GPU-kernel latency. TTT diagnostics @32k: ‖W‖
14.8→15.1 (flat, no drift/divergence), inner loss 0.032→0.0035, η̄≈0.42 flat.
Online-vs-minibatch sequential divergence: rel err 0.162 (chunk-frozen-grad
semantics matter; sequential decode must replicate them, not online GD).
Single seed: Δ(TTT−gated) <1pt is within plausible seed noise, but G1 needs
+10/+15pts, so the fail verdict is robust to noise.

## 4. Binding constraint (MEASURED)

Not inner-loop stability (trace above is flat/stable; G2 exact). The binding
constraint is **update-rule erosion vs accumulation under consistent
overwrites**, measured three ways: (1) within-arm LS-oracle gaps — lin sits
AT its bound (0.9555 actual vs 0.9544 oracle) while ttt (+0.131) and gated
(+0.086) leave 9–13pts unrealised: error-correcting writes perturb every
other association (k_j·k_i ≠ 0), pure accumulation does not erase;
(2) gap buckets — associations not refreshed for >512 pairs collapse to
0.06–0.10 for ttt/gated vs 0.71 for lin; (3) length slope — lin *improves*
with length (0.932→0.956, consistent rewrites raise accumulation SNR ∝√count)
while ttt/gated decline (0.726→0.614 / 0.722→0.620). Caveat that bounds the
claim: this task has NO association changes (σ fixed per sequence), which is
precisely the regime favouring accumulation; delta/TT should win when values
are overwritten with *new* targets. The prototype therefore falsifies
"TTT > gated delta" in the consistent regime and is silent on the
update-heavy regime — it does not reproduce the paper's LM-perplexity setting.
Cross-arm oracle differences (0.95/0.74/0.71) also reflect separately trained
view geometry, not recurrence alone; only within-arm gaps isolate recurrence.

## 5. Integration sketch for DormouseModel

Kind plumbing (measured locations): add `"ttt"` to `ATTENTION_KINDS`
(`src/dormouse_train/config.py:38`), dispatch in `Block`
(`src/dormouse_train/model/block.py:137`, today `kind == "kda"` else GQA),
new module `src/dormouse_train/model/ttt.py`, config keys beside
`attn_pattern`/`kda_chunk` (`config.py:321-332`), counters under
MissingReport discipline (inner-loss mean, ‖W‖, η mean) from step 0.
Placement vs period-4 `["kda","kda","csa","hca"]`
(`research/NEXT-MODEL-ARCH-v3.md:25`): **verdict REJECT as KDA replacement,
no complement slot either** — §3 shows TTT ≈ gated delta (<1pt, G1 fail by
>10pts) and both trail plain decayed accumulation in this regime; gated delta
also has a production chunkwise form and deterministic writes.
Revisit only on an update-heavy (remapping) or real-LM perplexity test,
which is the paper's actual claim domain. Plumbing below is conditional
on such a retest passing.
CUDA graph (`--graph`, captured whole step, `src/dormouse_train/train/graph.py`):
dual-form chunked training is **fixed-shape tensor ops with no host sync and
no data-dependent control flow**, so it is capturable in principle at the fixed
train window (4096 tokens / b=16 = 256 chunks) — unlike sequential/primal form,
whose Python loop over a *variable* decode length cannot be captured (graph
replay fixes shapes/addresses; graph.py already refuses device-dependent
host-side choices, :125-177). Hazards if captured: (1) W is a transient
activation chain across 256 chunks — must live at fixed addresses per replay
and be re-zeroed/re-inited from θ_init each step (no cross-step state);
(2) backward through the dual form is ordinary matmul backward (no explicit
double-backward), but memory for chunk intermediates ×256 chunks is the real
cost — graph private pool sizing must include it; (3) decode stays outside the
graph (primal loop, dynamic T). Verdict: capture dual training, refuse primal/
decode inside graph; add a `_refuse`-style check naming `ttt`+primal arms.
State bytes at d768: production KDA/layer = 12 heads × 64×64 × 4 B = 192 KiB
(fp32; NEXT-MODEL §4 totals 1.12 MiB over 6 KDA layers). TTT as a single
d×d matrix: 768² × 4 B = 2.25 MiB/layer (12× KDA) — untenable as drawn;
multi-head 64-dim heads (paper-style per-head views) = same 192 KiB/layer as
KDA plus θ_init per head. Serving: base θ can be ternarised but W updates run
fp32 per sequence (FRONTIER-IDEAS §7a risk, carried).

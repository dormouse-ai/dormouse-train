# Frontier mechanisms 2024–2026 vs our stack — literature scan

Date: 2026-12-12. Scope: primary sources only (arXiv papers read via alphaXiv page
extraction; no training run, no downloads >5 MB). Question: which 2024–2026 mechanisms
beyond our current stack (KDA/GQA hybrid, ternary TSCT, loops, StepJEPA, tape, IVF
memory, native multimodal patches) could plausibly make a model top-tier at sufficient
params/data, and which fit our constraints (1-GPU training eventually, ternary export,
~200M–1B params, infinite-context goal)?

Evidence labels: **VERIFIED** = numbers read on paper pages; **ABSTRACT** = abstract-page
numbers only; **REPORT** = alphaXiv structured report summarizing the primary paper
(provisional until re-read); **SCAN-NEGATIVE** = no qualifying 2024–2026 primary source
found. 18 primary papers consulted (table at end). Costs marked ~(est.) are my estimates.

## Ranked summary

| # | Mechanism | Verdict | One-line reason |
|---|-----------|---------|-----------------|
| 1 | Mixture-of-Recursions (MoR) on existing loops | ADOPT | Only mechanism with isoFLOP wins at our exact scale (135M–1.7B) plus a 700B corroboration; sharing also shrinks ternary export |
| 2 | Multi-token prediction (auxiliary heads) | ADOPT | Proven capability gain at 13B and in production (DeepSeek-V3); train-time-only cost, heads dropped at export |
| 3 | RLVR/GRPO post-training | ADAPT (post-train stage) | Largest known small-model reasoning lever with verifiable rewards (MATH 51.7% @7B); fits our agentic verifiable data |
| 4 | MoBA block-sparse attention | ADAPT | 8B/1M-context parity with full attention at 6.5× prefill speedup; block gating reuses our IVF partition machinery |
| 5 | Test-time-training fast weights (TTT-Linear layer) | ADAPT (research bet) | Only candidate targeting our known weakness: fixed-state layers plateau after ~16k tokens; TTT keeps improving to 32k at 1.3B |

First reserve: MLA (proven, but serving-memory win only; our attention layers are few).
Rejected outright: Deep Equilibrium/implicit depth, language diffusion (LLaDA-class) for
the mainline, Jacobi/self-speculation as a capability mechanism (inference-only),
JEPA world-model planning for the LM core, BLT tokenizer replacement (watch, not reject).

---

## 1. Recurrent-depth scaling — Huginn, Ouro/LoopLM, looped scaling studies

Mechanism: weight-tied transformer block iterated R times per token; latent reasoning
depth is decoupled from parameter count and can grow at test time.

Strongest measured results:
- **Huginn** (Geiping et al., arXiv:2502.05171, 17 Feb 2025) [ABSTRACT]: 3.5B params,
  800B tokens; extra test-time recurrence improves reasoning "up to a computation load
  equivalent to 50B parameters"; per-token adaptive compute and KV sharing emerge.
- **Ouro / LoopLM** (Zhu et al., arXiv:2510.25741, 29 Oct 2025) [ABSTRACT]: 1.4B and
  2.6B models, 4 loops, 7.7T training tokens, claimed to match up to 12B SOTA LLMs.
  Caveat: 7.7T tokens is a large data advantage over the baselines it is compared to;
  the "matches 12B" claim is confounded by tokens, not loops alone.
- **Looped scaling at 700B** (Xiaomi, arXiv:2612.13385, 8 Dec 2026) [VERIFIED p.1]:
  expert-tied loop adds +0.74% params, matches depth-upcycling (+38% params) on 3 agentic
  benchmarks, +8.5–20.9 pass-rate points over unlooped, 11–36% fewer generated tokens,
  self-regularizing (higher train loss, −11% validation loss under 8× repetition).
  Caveat: SFT-stage study on a pretrained 700B MoE (87B agentic tokens), not pretraining
  from scratch; 4 days old at scan date, unreplicated.

Why frontier-defining: it breaks the params↔depth coupling — a third scaling axis
besides size and data, with test-time elasticity for free.

Compatibility: **ADAPT** (we already loop; the delta is how). Weight sharing suits
ternary export (one copy of the block). Watch-outs: loops multiply FLOPs/token and KV
planes (2026 follow-ups are largely about loop KV-cache cost; KV-sharing variants exist
in both Huginn and MoR). KDA layers inside a loop are fine (state resets per loop pass
by design choice, must be decided explicitly).

Cost @200M–1B ~(est.): params unchanged vs unlooped at same block size; FLOPs/token ×R
(R=2–4 typical) unless adaptive exit; data unchanged.

Cheapest decisive test (≤1 GPU-h): 40M-param hybrid, 0.5B tokens, isoFLOP arms
{loops=1, loops=4 fixed}; compare BPB and BPB-vs-loop-count curve at inference.

## 2. Deep Equilibrium / implicit depth — REJECT (evidence: SCAN-NEGATIVE)

Mechanism: layer defined as fixed point z* = f(z*, x); train via implicit differentiation
instead of unrolling.

Strongest measured result: none found. No 2024–2026 primary source demonstrates an
implicit-depth language model at ≥1B scale. The frontier recurrent-depth papers above
deliberately use finite unrolling with per-loop losses/exits; the foundational DEQ work
is pre-window (2019). Implicit differentiation adds solver instability on top of an
unproven-at-scale formulation.

Verdict: **REJECT**. Hype without scaling evidence in-window; finite unrolling (MoR)
dominates it on every axis we care about. No test proposed.

## 3. Multi-token prediction (MTP)

Mechanism: auxiliary heads/modules predict tokens t+2…t+k during training (densifies
signal, forces lookahead representations); heads can be dropped at inference (DeepSeek
style) or kept as drafters (Meta style).

Strongest measured results:
- **Gloeckle et al.** (arXiv:2404.19737, 2024) [ABSTRACT]: 13B models solve +12% more
  HumanEval and +17% more MBPP problems than next-token baselines; gains grow with size;
  4-token heads give up to 3× faster inference.
- **DeepSeek-V3** (arXiv:2412.19437, Dec 2024) [ABSTRACT + REPORT]: sequential MTP
  module (D=1 extra token); second-token acceptance 85–90%; 1.8× tokens/s in speculative
  use; ablation reported as improving most benchmarks. Exact ablation deltas not
  retrieved in this scan.

Why frontier-defining: rare free lunch — better data efficiency in training, faster
decoding after, orthogonal to architecture.

Compatibility: **ADOPT**. Train-time-only cost; drop heads at ternary export (no ternary
drafters needed). Stacks with loop exit gates (§9) for self-speculation.

Cost @200M–1B ~(est.): +1 small transformer block per extra predicted token in DeepSeek
form (~+3–5% train params for D=1); zero inference cost if dropped.

Cheapest decisive test (≤1 GPU-h): add 4-token auxiliary heads to the §1 test run;
iso-token BPB + a small code/math eval delta decides.

## 4. Latent/compressed attention (MLA) — GQA→MLA evidence

Mechanism: cache a low-rank latent KV vector per token instead of per-head K/V;
reconstruct heads on the fly; RoPE decoupled into a small shared component.

Strongest measured result: **DeepSeek-V2** (arXiv:2405.04434, Jun 2024) [ABSTRACT]:
236B total / 21B active, 8.1T tokens; KV cache −93.3% and 5.76× generation throughput
vs DeepSeek 67B dense at maintained quality. MLA retained in V3 (671B).

Why frontier-defining: at serving scale it removes the KV-cache wall; quality parity
with MHA at a fraction of cache bytes.

Compatibility: **ADAPT (defer)**. Applies only to our GQA attention layers; KDA layers
already carry O(1) state, so the infinite-context win is confined to the few attention
layers. At 200M–1B on 1 GPU, training compute binds before KV memory does. Becomes
first-order only if attention-layer count or serving context grows.

Cost @200M–1B ~(est.): params ~neutral (down/up projections); KV bytes/token −90%+;
small extra compute per token for latent up-projection.

Cheapest decisive test (CPU, minutes): post-hoc low-rank approximation of trained GQA
layers — BPB at fixed KV bytes for latent ranks vs GQA groups. Weak (post-hoc) but
directionally decisive before any reimplementation.

## 5. Native sparse attention (NSA)

Mechanism: three trainable paths — compressed coarse tokens, top-n selected fine tokens,
sliding window — with hardware-aligned Triton kernels, end-to-end trainable.

Strongest measured result: **NSA** (Yuan et al., arXiv:2502.11089, 27 Feb 2025)
[ABSTRACT + REPORT]: 27B GQA+MoE backbone pretrained on 270B tokens; lower pretraining
loss than the full-attention twin; at 64k context: 11.6× decode, 9.0× forward, 6.0×
backward speedup vs full attention.

Why frontier-defining: first sparse-attention design shown natively trainable at
pretraining scale without quality loss — sparsity stops being an inference hack.

Compatibility: **ADAPT (behind MoBA)**. Same scope limit as MLA (attention layers only),
plus real kernel-engineering cost on a 1-GPU program. MoBA (§6) gets most of the win
with far less custom-kernel work; NSA's compression path overlaps KDA's job.

Cost @200M–1B ~(est.): FLOPs/token ↓ at long context; dominant cost is kernel dev time,
not FLOPs.

Cheapest decisive test (inference-only, minutes): on an existing checkpoint, measure
attention mass captured by top-k blocks — if ≤k blocks hold ~all mass, block sparsity
of either flavor will work; if not, neither will.

## 6. MoBA — mixture of block attention with measured quality

Mechanism: MoE-style gating over KV blocks (mean-pooled block keys scored per query,
top-k blocks attended); interpolates between full and sparse attention per layer.

Strongest measured result: **MoBA** (Lu et al., arXiv:2502.13189, 18 Feb 2025)
[ABSTRACT + REPORT]: 8B models at 1M-token context; RULER@128k 0.7818 vs 0.7849 for the
full-attention twin (62.5% sparsity); prefill speedup 6.5× at 1M tokens; deployed in
Kimi's long-context serving.

Why frontier-defining: production-validated long-context scaling at 8B with a gate
simple enough to implement in plain PyTorch — no custom kernels required to start.

Compatibility: **ADAPT**. Block keys are mean-pooled centroids — structurally the same
object as our IVF partitions, so the IVF index machinery and intuition transfer.
Scope: attention layers only; pairs with KDA for the recurrent bulk.

Cost @200M–1B ~(est.): gate overhead small (one pooled matmul); attention FLOPs ↓ as
(1−sparsity) at long context; no extra params beyond the gate.

Cheapest decisive test: the §5 attention-mass probe, then 1-day prototype: MoBA gate on
one attention layer of a 100M hybrid at 32k context, BPB vs dense at isoFLOP.

## 7a. Test-time training layers (fast weights)

Mechanism: RNN hidden state is itself a small model (linear or 2-layer MLP) updated by
gradient steps on self-supervised loss during the forward pass — including at test time.

Strongest measured result: **TTT layers** (Sun et al., arXiv:2407.04620, 5 Jul 2024)
[VERIFIED abstract + scaling fig.]: 125M–1.3B; TTT-Linear/MLP match transformer
perplexity at 8k isoFLOP and keep reducing perplexity out to 32k, while Mamba plateaus
after 16k.

Why frontier-defining: directly attacks the fixed-state compression ceiling of linear
recurrence — the core weakness of our KDA layers for the infinite-context goal.

Compatibility: **ADAPT as research bet** (ranked #5). The TTT state is a persistent
per-sequence learned state, conceptually adjacent to our tape. Risks: inner-loop GD in
training is finicky and slower per step; ternary export keeps base weights ternary but
serving must run fp test-time updates per sequence (state machine complexity).

Cost @200M–1B ~(est.): +30–100% step time depending on mini-batch form; state size =
small MLP weights per layer (not per token).

Cheapest decisive test (≤1 GPU-h): 30M hybrid, replace one KDA layer with TTT-Linear,
200M tokens; decisive metric = perplexity-vs-position slope beyond 16k vs the KDA twin.

## 7b. Titans neural memory — ADAPT (watch; overlaps IVF/tape)

Mechanism: attention (short-term) + a learned MLP long-term memory updated during the
forward pass by GD, with surprise-weighted writes and decay; optional persistent memory.

Strongest measured result: **Titans** (Behrouz et al., arXiv:2501.00663, 31 Dec 2024)
[ABSTRACT only]: beats transformers and modern linear recurrent models on LM/reasoning/
genomics/time-series; scales beyond 2M context with better needle-in-haystack accuracy
than baselines. Parameter scale of the LM experiments **unverified** in this scan; no
independent replication found.

Why frontier-defining (if true): parametric memory with learned write/forget rules is
the principled version of external memory.

Compatibility: **ADAPT/watch**. Overlaps our IVF memory and tape bets; parametric memory
is opaque and uneditable vs explicit retrieval. Do not stack both bets blind.

Cost @200M–1B ~(est.): memory MLPs add ~10–25% params; forward-pass GD cost similar
to TTT.

Cheapest decisive test (≤1 GPU-h): synthetic associative recall at 100k tokens —
Titans-style MLP memory layer vs our IVF retrieval baseline at matched state bytes.

## 8. Language diffusion (LLaDA-class) — REJECT for mainline

Mechanism: masked-diffusion training (predict randomly masked tokens, bidirectional
attention), iterative unmasking at generation.

Strongest measured result: **LLaDA** (Nie et al., arXiv:2502.09992, Feb 2025)
[VERIFIED abstract + Fig. 1]: 8B from scratch, competitive with LLaMA3-8B across
general/math/code benchmarks; beats GPT-4o on a reversal-poem task.

Why frontier-defining (claimed): proof that AR is not the only scalable LM paradigm;
parallel generation and reversal-curse fixes.

Compatibility: **REJECT**. Bidirectional masked attention breaks our causal KDA hybrid,
streaming tape, and infinite-context design; generation needs many refinement steps
(inference cost); ternary-export story unproven for diffusion sampling. Real science,
wrong stack. Keep as literature watch only.

Cost @200M–1B: training ~AR-comparable; inference multiplies by refinement steps.
Cheapest test: none proposed (incompatible, not merely expensive).

## 9. Self-speculative / Jacobi decoding — ADAPT as inference layer only

Mechanism: draft tokens from early layers/heads/loops, verify in parallel with the full
model (LayerSkip, Medusa); Jacobi-style parallel refinement is the same family.

Strongest measured results:
- **LayerSkip** (Elhoushi et al., arXiv:2404.16710, 2024) [ABSTRACT]: early-exit +
  self-speculative decoding on Llama pretrain/finetune; speedups up to 2.16×
  (summarization), 1.82× (code), 2.0× (parsing), no auxiliary modules.
- **Medusa** (Cai et al., arXiv:2401.10774, Jan 2024) [ABSTRACT]: extra decoding heads +
  tree verification; >2.2× lossless, 2.3–2.8× with backbone finetuning.

Why frontier-defining: it is not — it changes latency, not capability. Jacobi decoding
as a standalone paradigm has no quality-scaling evidence beyond this speedup family.

Compatibility: **ADAPT**. Loop exit gates (§1/§11) and MTP heads (§3) give drafts for
free; verification cost on 1 GPU is the constraint. Zero effect on ternary export if
drafts reuse exported weights.

Cost @200M–1B: inference-only; ~2× latency win when accepted, wasted compute when not.
Cheapest decisive test (inference-only): exit-layer sweep on an existing checkpoint —
acceptance rate × speedup at matched output quality.

## 10. Mixture-of-Depths / early exit

Mechanism: per-layer top-k token routing — only k tokens per layer get attention+MLP
compute, others pass through the residual stream; static graph, dynamic allocation.

Strongest measured result: **MoD** (Raposo et al., arXiv:2404.02258, 2 Apr 2024)
[VERIFIED abstract]: matches vanilla transformers isoFLOP and up to ~50% faster sampling;
an isoFLOP-optimal variant gains ~1.5% on final log-probability.

Why frontier-defining: compute allocation becomes learned per token; predictable total
budget with hardware-friendly static shapes.

Compatibility: **ADAPT via MoR** (§11 subsumes it: MoR = MoD routing over recursion
depth instead of layers, plus parameter sharing). Pure early-exit variants (LayerSkip,
§9) are inference-only and already counted there.

Cost @200M–1B ~(est.): −30–70% FLOPs/token at parity (paper-scale numbers); router cost
negligible.

Cheapest decisive test: folded into the §11 MoR test (router on/off arm).

## 11. Mixture-of-Recursions (MoR)

Mechanism: shared layer stack reused across recursion steps (LoopLM, §1) + lightweight
per-token router deciding recursion depth per token; KV-sharing variant reuses first-pass
KV to cut memory; attention computed only among tokens still active at each depth.

Strongest measured result: **MoR** (Bae et al., arXiv:2507.10524, 14 Jul 2025)
[VERIFIED abstract + Table 3]: 135M–1.7B on FineWeb-Edu; new Pareto frontier — at equal
training FLOPs (16.5e18 in the reported comparison) and smaller sizes than vanilla,
lower validation NLL and higher few-shot accuracy, higher throughput than vanilla and
fixed-recursion baselines.

Why frontier-defining: unifies the two proven efficiency axes (parameter sharing +
adaptive compute) in one mechanism, demonstrated exactly at our target scale.

Compatibility: **ADOPT — ranked #1**. We already have loops; MoR is the missing router +
KV-sharing discipline. Sharing shrinks unique ternary weights at export; adaptive exit
caps the FLOPs/token multiplier that is loops' main cost.

Cost @200M–1B ~(est.): params well below vanilla at matched effective depth; FLOPs/token
between 1× and R× depending on router entropy (design target ~1.2–1.5×).

Cheapest decisive test (≤1 GPU-h): extend §1 test with MoR router + KV-share arms at
40M/0.5B tokens; decisive metrics = BPB at isoFLOP and mean loops/token.

## 12. RLVER/RLVR post-training at small scale — ADAPT (post-train stage)

Mechanism: policy optimization against verifiable rewards (exact-match math, unit tests,
tool-call success); GRPO removes the critic/value model, keeping memory low.

Strongest measured result: **DeepSeekMath** (Shao et al., arXiv:2402.03300, Feb 2024)
[ABSTRACT]: 7B base + 120B math tokens + GRPO → 51.7% MATH (60.9% with self-consistency),
approaching GPT-4-level open-model territory at the time; GRPO introduced there.

Why frontier-defining: at fixed pretraining, RLVR is currently the largest known
reasoning lever per training FLOP, and it is recipe, not architecture — it stacks on
any base model, including ours.

Compatibility: **ADAPT**. No architecture change; our verifiable agentic/tool data is
the natural reward source. Open risk specific to us: RL in fp master weights followed by
ternary export — quality retention through TSCT quantization must be measured, not
assumed. Rollout generation dominates cost on 1 GPU.

Cost @200M–1B ~(est.): no critic (GRPO) keeps optimizer memory ≈ SFT; generation
rollouts ≈ 5–20× the FLOPs of an SFT pass over the same prompts.

Cheapest decisive test (≤1 GPU-h): GRPO for ~200 steps on the current ≤1B checkpoint
with verifiable math/code prompts; measure reward lift and post-ternary-export delta.

## 13. World-model latent planning (V-JEPA 2) — REJECT for LM core

Mechanism: action-free JEPA pretraining on video (predict masked latent representations,
no pixel reconstruction), then a small action-conditioned predictor for planning.

Strongest measured result: **V-JEPA 2** (Assran et al., arXiv:2506.09985, 11 Jun 2025)
[VERIFIED abstract]: >1M hours of internet video pretraining; 77.3 top-1
Something-Something v2; 39.7 R@5 Epic-Kitchens-100 action anticipation; 84.0
PerceptionTest / 76.9 TempCompass when aligned to an 8B LLM; zero-shot real-robot
pick-and-place after <62 h of robot-video post-training, no task-specific training.

Why frontier-defining (in its lane): latent world models that plan in representation
space without reconstruction, transferring zero-shot to robots.

Compatibility: **REJECT for the LM stack**. The evidence regime (1M-hour video corpora,
robot interaction data) does not exist in our program; our StepJEPA already carries the
latent-prediction bet for our data. Lesson kept: small action-conditioned post-training
on a frozen predictive representation is cheap and effective — applicable to our
agentic trajectories without importing the video stack.

Cost/test: n/a for LM purposes; no test proposed.

## 14. Byte-level / patchified unified tokenizers (BLT-class) — ADAPT/watch

Mechanism: no fixed vocabulary; bytes grouped into entropy-sized patches (lightweight
byte encoder/decoder + latent patch transformer); compute allocated by patch entropy.

Strongest measured result: **BLT** (Pagnoni et al., arXiv:2412.09871, 13 Dec 2024)
[VERIFIED abstract + Fig. 1]: FLOP-controlled scaling study to 8B params / 4T bytes;
matches BPE-token models at fixed inference FLOPs and improves scaling when patch size
and model size grow together; better long-tail/noise robustness qualitatively.

Why frontier-defining: removes the tokenizer as a fixed, language-biased bottleneck and
adds patch size as a scaling axis — directly relevant to unified multimodal input.

Compatibility: **ADAPT/watch, not adopted**. We already have native multimodal patches;
BLT-class entropy patching conflicts with the current tokenizer32k pipeline and tape
bookkeeping, and the win at 200M–1B is unproven (their crossover appears at larger
inference budgets). Revisit if tokenizer brittleness becomes the binding constraint.

Cost @200M–1B ~(est.): byte-level local models add per-byte FLOPs; net win only when
patch size grows with model size.

Cheapest decisive test (CPU): entropy-patch segmentation statistics on our corpus +
per-byte rescoring of the current model — measures headroom before any re-architecture.

---

## Ranked TOP-5 for our program

1. **MoR on existing loops** — isoFLOP Pareto win proven at 135M–1.7B (our exact scale)
   plus 700B corroboration; sharing shrinks ternary export; router caps loop FLOPs.
2. **MTP auxiliary training** — +12–17% code-problem gains @13B (Gloeckle), production
   validation in DeepSeek-V3 (85–90% acceptance, 1.8× TPS); train-time-only cost.
3. **RLVR/GRPO post-training** — MATH 51.7% @7B from GRPO (DeepSeekMath); biggest
   reasoning lever per FLOP at small scale; our verifiable agentic data is reward-ready.
4. **MoBA block-sparse attention** — RULER@128k parity (0.7818 vs 0.7849) @8B/1M ctx,
   6.5× prefill; gating reuses IVF partition machinery; serves infinite-context goal.
5. **TTT-Linear fast-weight layer** — only candidate that fixes the measured fixed-state
   plateau (>16k tokens, Mamba-class) at 1.3B scale; tape-adjacent state, high variance.

## Explicitly rejected, and why

- **Deep Equilibrium / implicit depth** — no 2024–2026 primary LM scaling evidence found
  (scan-negative); frontier work chose finite unrolling. Hype without scaling evidence.
- **Language diffusion (LLaDA-class) for the mainline** — real 8B parity result, but
  bidirectional masked generation is architecturally incompatible with our causal
  KDA/tape/streaming stack and multiplies inference steps. Wrong stack, not bad science.
- **Jacobi/self-speculation as a capability mechanism** — proven 1.8–2.8× latency wins
  (LayerSkip, Medusa), zero quality mechanism. Adopted only as inference layer (§9).
- **JEPA world-model planning for the LM core** — V-JEPA 2's regime is 1M-hour video +
  robot data; no transfer path to our text/agentic stack beyond what StepJEPA does.
- **BLT tokenizer replacement (for now)** — evidence is real (≤8B/4T bytes) but the
  crossover favors larger inference budgets; conflicts with tokenizer pipeline and tape.

## Sources (18 primary papers consulted)

| Paper | arXiv | Date | Evidence |
|-------|-------|------|----------|
| Huginn — recurrent depth | 2502.05171 | 2025-02-17 | ABSTRACT |
| Ouro / LoopLM | 2510.25741 | 2025-10-29 | ABSTRACT |
| Looped scaling @700B (MiMiMo) | 2612.13385 | 2026-12-08 | VERIFIED p.1 (fresh, SFT-only) |
| MoR | 2507.10524 | 2025-07-14 | VERIFIED abstract + Table 3 |
| MTP (Gloeckle et al.) | 2404.19737 | 2024 | ABSTRACT |
| DeepSeek-V3 (MTP, MLA) | 2412.19437 | 2024-12-27 | ABSTRACT + REPORT (ablation deltas not retrieved) |
| DeepSeek-V2 (MLA) | 2405.04434 | 2024-06-19 | ABSTRACT |
| NSA | 2502.11089 | 2025-02-27 | ABSTRACT + REPORT (27B/270B, speedups) |
| MoBA | 2502.13189 | 2025-02-18 | ABSTRACT + REPORT (RULER, speedups) |
| TTT layers | 2407.04620 | 2024-07-05 | VERIFIED abstract + fig. |
| Titans | 2501.00663 | 2024-12-31 | ABSTRACT only (LM scale unverified) |
| LLaDA | 2502.09992 | 2025-02 | VERIFIED abstract + Fig. 1 |
| BLT | 2412.09871 | 2024-12-13 | VERIFIED abstract + Fig. 1 |
| Mixture-of-Depths | 2404.02258 | 2024-04-02 | VERIFIED abstract |
| LayerSkip | 2404.16710 | 2024 | ABSTRACT |
| Medusa | 2401.10774 | 2024-01 | ABSTRACT |
| DeepSeekMath (GRPO) | 2402.03300 | 2024-02 | ABSTRACT |
| V-JEPA 2 | 2506.09985 | 2025-06-11 | VERIFIED abstract |

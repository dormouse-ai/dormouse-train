# JEPA for a 17.8M, 2B-token text model

Verdict: **defer**. Do not add a JEPA objective to the 2B-token run as it stands. No text-domain
measurement shows that a latent-prediction objective reaches the same loss with fewer tokens. The
one applicable variant is cheap enough to test, so the answer is "run the kill test", not "never".

The model in question: 17,783,999 parameters (measured by instantiating `configs/archive/diag_scan.toml`),
3 blocks (2 KDA + 1 GQA) looped 8 times, d_model 768, vocab 32768, batch 1, seq 2048, 16 GB card,
8.4 GB in use.

## 1. What actually exists

| method | citation | predicts | target encoder | validated at | modality |
|---|---|---|---|---|---|
| I-JEPA | Assran et al., arXiv:2301.08243, CVPR 2023 | latent blocks | EMA of context encoder, tau 0.996 to 1.0 | ViT-H/14, ImageNet-1K, 300 epochs, 16 A100 under 72 h | images |
| V-JEPA | Bardes et al., arXiv:2404.08471, 2024 | latent spatio-temporal features | EMA, 0.998 to 1.0 | ViT-H/16, 2M videos, 90k iters, batch 3072 | video |
| V-JEPA 2 | Assran et al., arXiv:2506.09985, 2025 | latent features | EMA | 1B encoder, 1M+ hours video; 300M action model on 62 h robot data | video |
| V-JEPA 2.1 | arXiv:2603.14482, 2026 | dense latent features | EMA (family recipe) | Meta video family | video |
| LeJEPA | Balestriero & LeCun, arXiv:2511.08544, 2025 | latent views + SIGReg | none (no EMA, no teacher, no stop-grad) | 60+ architectures, ViT up to 1.8B, ImageNet 79% ViT-H/14 linear | vision |
| PRH-JEPA (text side) | Balestriero & LeCun, arXiv:2610.39302, 2026 | latent caption views | none (LeJEPA/SIGReg) | BERT 11M to 335M; 145k captions to texts of 940M images | text, paired captions |
| LLM-JEPA | Huang, LeCun, Balestriero, arXiv:2509.14252, 2025 | LLM hidden state of a paired view | none; tied predictor, target is the other view | 1B to 8B fine-tuning; 1B pretraining on synthetic NL-RX | text, paired views |
| T-JEPA | Dinh & Vo, arXiv:2607.23531, 2026 | latent masked spans | EMA BERT-Large, tau 0.996 | BERT-Large 340M, 100k C4 sentences (3M for downstream) | text encoder |
| NextLat | Teoh et al., arXiv:2511.05963, NeurIPS 2026 | next hidden state h(t+1) | own next state, stop-grad | 1.32B, 100B FineWeb-Edu tokens | text |
| HiLP | Shi et al., arXiv:2608.05806, 2026 | hierarchical next latent | own state, stop-grad | 1B, 100B tokens | text |
| LeVJEPA scaling | Liu et al., arXiv:2612.06223, 2026 | video latents | LeJEPA-style | 5.5M to 1.01B, ~170k hours video | video |

LeJEPA is the "JEPA that just came out" in the sense that made the current wave (Nov 2025). The
freshest high-profile items are PRH-JEPA (Oct 2026, 678 votes) and the LeVJEPA scaling law
(3 Dec 2026, 108 votes). Both are covered below.

`Text-JEPA` (Le et al., Springer LNCS 16138, 2026) is natural language to first-order logic, not
pretraining. I did not read it; it is cited here from the reference list of arXiv:2607.23531.
StepJEPA (arXiv:2611.40377) is latent reasoning, not pretraining. The rest of the 2026 output
(UMM-JEPA, U-JEPA, MM-LeJEPA, LocaLeJEPA) is multimodal or vision.

## 2. Which apply to 17.8M text next-token pretraining

**I-JEPA, V-JEPA, V-JEPA 2, LeVJEPA**: reject. Vision and video only. Video JEPA is now measured
to be data-efficient (LeVJEPA fits C^-0.176 against Chinchilla's C^-0.154, and a data exponent
larger than the model exponent), but that says nothing about a discrete token stream.

**LeJEPA / SIGReg**: the mechanism applies, the evidence does not. SIGReg is a batch statistic over
embeddings; a language model has no augmentation views, so the only available vectors are token
positions. The direct test exists: 110M Llama, 10B FineWeb tokens, lambda 0.01 (arXiv:2607.17019).
It cuts hidden-state anisotropy by 38%, raises perplexity by less than 0.35% in every paired seed,
and gives no consistent zero-shot gain. That is a geometry change at a small loss cost, not a
sample-efficiency gain. The LeJEPA critique (arXiv:2611.31216) also shows SIGReg accepts rank-75%
batches as isotropic; LeJEPA embeddings have participation ratio 22.6 of 64 in practice.

**LLM-JEPA**: does not fit the data. It needs two views of one fact (text/code, paraphrase, or two
captions). A 2B-token raw stream has no such pairs. The ablation quoted in the T-JEPA comparison
(arXiv:2607.23531, Table 4, attributing it to Huang et al.) is the decisive fact: with the
generative-loss weight at zero (JEPA alone) accuracy is 0.00%, rising monotonically as the
generative term returns. The reported gains are fine-tuning at 1B to 8B with paired data, at about
2x training compute.

**T-JEPA (pure text JEPA)**: reject. BERT-Large trained with latent prediction only on 100k C4
sentences collapses: mutual-information proxy saturates below 0.35 nats, effective rank falls to
1.57, downstream classification is at chance and retrieval is zero. The same paper's table shows
LLM-JEPA and DLLM-JEPA both keep a generative term; JEPA is never the sole text objective.

**NextLat / HiLP**: the only text-compatible form. NextLat predicts the model's own next hidden
state from (h_t, x_t+1) with a stop-gradient; no pairs, no EMA, no batch statistic, an MLP
predictor, and the predictor is dropped at inference. At 1.32B and 100B tokens it reports
downstream gains and faster speculative decoding, not a tokens-to-loss multiplier. HiLP reports
HumanEval 10.58 (NextLat) and 11.33 (HiLP) against 8.77 for NTP at 1B/100B, with no confidence
interval.

**PRH-JEPA text side**: the only positive text number in the literature, and it is not a language
modelling number. A 109M BERT trained with LeJEPA on multiple captions of the same image reaches
the DINOv2 alignment that next-token prediction reaches with 42x more samples (14x more text
tokens) on the same corpus. The target is cross-modal alignment, the views are human captions
grouped by image, and the result is contested: a single-seed re-analysis (arXiv:2611.good-views-
hidden-in-plain-sight) reads the same paired-NTP checkpoint at h([SEP]) instead of mean-pooling and
gets Flickr R@1 24.5% against the JEPA's 24.6%. At web scale, sampled-continuation readouts bring
paired NTP within 0.6 points on Flickr retrieval, though the JEPA still leads on WIT 10-NN. The
re-analysis is a blog post, not peer reviewed.

## 3. The two claims

(a) **JEPA learns better representations.** This is well supported in vision: I-JEPA beats MAE on
linear probe and is 10x cheaper than MAE ViT-H/14; LeJEPA reaches 79% with a frozen ViT-H/14; the
PRH paper gives a theorem for alignment up to rotation. It is irrelevant here. The product is a
decoder that emits tokens, and the audit (arXiv:2605.15394, 22 auxiliaries on Llama-3.2-1B) shows
representation work and decoded accuracy are weakly coupled: BYOL-LLM, the exact predictor + EMA +
stop-grad cell, lands at +0.60 pp on NL-RX-TURK (p = 0.64) and 0.00 pp on SYNTH; decoder-visible
JEPA at +0.04 pp (p = 0.96) under full fine-tuning.

(b) **JEPA learns more per token.** No text-domain measurement exists. The 42x is alignment with
paired views; the theory (arXiv:2605.27734) proves O(v m^3) samples for latent prediction against
O(v m^(L+1)) for token SSL, but on a random hierarchical grammar with unambiguous production
rules. The paper itself says the needed experiment is a controlled data2vec-versus-NTP sweep on
real text as P varies, and that has not been run. State this plainly: there is no measured
tokens-to-equal-loss result for a JEPA objective in text pretraining.

## 4. Cost arithmetic

P0 = 17.78M. One step is 2048 tokens, about 6 P0 T = 218 GFLOP forward+backward.

**EMA target encoder.** Parameters +17.78M, storage +67.8 MB in fp32 (+33.9 MB bf16). No gradients
and no Adam state, so it adds about 28% of the model-state memory (weights + Adam + grads), not
100%. FLOPs are **not** free: the target still runs a forward pass, 2 P0 T = +33% per step. Only
the backward is saved. If the target runs the 8-pass loop, the same +33% holds relative to the
looped step.

**Predictor.** A 2-layer MLP 768-768-768 is 1.18M parameters (+6.6%), +6.6% FLOPs, +19 MB with
Adam. One transformer block at this width is 3.96M (+22%), +22% FLOPs. The NextLat MLP
(768-1536-1536-768) is 4.72M (+26.5%), +26.5% FLOPs.

**Full I-JEPA recipe**: +21.7M parameters (2.2x), +55% step FLOPs, +100 MB. **NextLat**: +4.7M
parameters, +27% FLOPs, +57 MB. **SIGReg**: +0.6M projector, under 1% FLOPs, +10 MB, but the
measured perplexity cost above.

At 8.4 GB of 16 GB, memory is not the constraint: worst case is about 9.2 GB. At 24,253 tok/s the
2B run is 22.9 h; +55% is 35.5 h. If compute were fixed instead of tokens, a 1.55x step cost needs
a 1.55x tokens-to-loss gain to break even, and the literature offers no text number at 1.55x.

One more arithmetic fact that weakens the premise: 2B / 17.78M = 112 tokens per parameter, 5.6x
the Chinchilla ratio of 20. The model is data-rich for its size, so the marginal value of "more per
token" is lower than at 20 tokens per parameter. The binding constraint is more likely capacity
than the objective.

## 5. Verdict

**Defer.** The cost is affordable, so this is not a resource decision; it is an evidence decision.
Every controlled text test is null or negative, and the one positive number measures alignment with
paired caption views, not loss per token. LeJEPA specifically should be rejected for this model:
vision-only, and the one text pretraining test is a small perplexity cost with no zero-shot gain.

The single measurement that would change the verdict: at fixed 2B tokens, does a text-compatible
latent auxiliary lower held-out BPB by at least 0.01 (about 0.7% relative) against the NTP control,
reproducibly across seeds? If yes, adopt. If null or negative at small P, reject for this run. The
full 2B comparison is 23 h per arm; the 100M test below is the proxy, and it is the favourable
regime for the claim, not the unfavourable one.

Why small P is the right test: the sample-complexity theory predicts the largest latent advantage
when samples are scarce, and convergence at large P. A miss at 100M tokens is therefore decisive
for 2B, while a hit at 100M would still need confirmation at 1B.
**Cheapest experiment.** Two arms, three seeds, 100M tokens each.

- A: `configs/archive/diag_scan.toml`, unchanged (NTP control).
- B: same, plus a NextLat head: 2-layer MLP 768 wide, d = 1, lambda_next = 1.0, lambda_KL = 1.0,
  stop-gradient on the target, predictor dropped at inference. No EMA, no paired views, no batch
  statistic.
- 48,828 steps at batch 1 x 2048; seeds 7, 17, 27; eval every 2,000 steps on the existing heldout
  bin; metric is held-out BPB from `tools/bpb_gate.py`, which already reports step time and peak
  VRAM. The flag must move a counter (a run that does not increment the objective counter is a
  failed run, not a null result).
- Cost: 69 min per run at 24k tok/s, about 7 h for six runs on the 5070 Ti.
- Expected effect: 0.000 +/- 0.005 BPB. With three seeds and an assumed seed sigma of 0.003, the
  minimum detectable paired difference is about 0.007 BPB, so the 0.01 threshold is testable.
  Adopt only on a paired p < 0.05 and a sign that holds at 200M tokens.

One code note before building anything. `loop_self_distill = 0.1` exists and needs no new
parameters, but it is not the mechanism `research/SELF_DISTILL.md` describes: the code distills
`pass_states[-1:]`, the last pass before the tail, from the post-tail final state, so earlier passes
are never taught (model.py:298-306). That is a tail-consistency term, not "the settled pass teaches
the early ones". If the free screen is wanted, fix the slice to `pass_states[:-1]` first; otherwise
skip it and run the A/B.

## 6. Not verified

- The 8.4 GB figure is the user's; I did not measure peak VRAM on the card.
- The 42x / 14x numbers are as stated in arXiv:2610.39302; I did not re-derive the token
  equivalence from its curves.
- arXiv:2611.good-views-hidden-in-plain-sight is a single-seed blog post, not peer reviewed.
- Text-JEPA (Springer LNCS 16138) was not read directly.
- The seed sigma used for the power estimate is an assumption; the first two seeds of arm A should
  set it before the decision rule is fixed.

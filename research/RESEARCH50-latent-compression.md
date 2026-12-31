# Latent compression scaling: decisive capacity/width probe (K, pooling, decoder)

Status: design only, no run. Input facts are measured in `LATENT-COMPRESS.md`
and `TOKEN-EFF.md`; this file pre-registers the sweep that separates the three
confounded variables in the K=2 failure: slot count/width, encoder pooling,
decoder capacity.

## 1. What is already measured (the constraints the design must respect)

Real paragraphs (`data-pretrain-bound/train.bin`, frozen `cont_v1_init.pt`
backbone, `tools/latent_compress_proto.py`, 96 rows, 1,382 filtered pieces,
mean 69.3 tok / 245.7 B per paragraph):

| representation | next-para AP/AUC | same-para bag AP | token top-1 (top-256) |
|---|---:|---:|---:|
| latent 2x64 (mean-pool -> slots) | 0.105 / **0.688** | 0.205-0.219 | **0.106** |
| pooled768 (raw mean-pool, diagnostic) | 0.080-0.129 / 0.656-0.681 | 0.230-0.241 | **0.107** |
| ctx256 hidden768 | 0.058 / 0.606 | — | — |
| persist256 (lexical) | **0.135** AP / 0.602 AUC | — | — |

(`LATENT-COMPRESS.md:71-105`, `latent-compress-results.json:222-358`. Gates:
recon top-1 >= 30%, next-step latent-linear AP >= 0.80x ctx256-linear at
>= 20 tok/slot. Recon failed; next-step passed on AUC, 0.77x on AP vs
persist256.)

Two facts decide the design:

1. **The bottleneck is pooling, not the slot projection.** pooled768 is
   6x wider than latent128 and scores identically on token top-1
   (0.107 vs 0.106, `LATENT-COMPRESS.md:104-114`). Mean-pooling destroys
   token order/identity before any slot exists (`step_jepa.py:139-142`:
   `encode(pooled)` is a linear map of the mean vector).
2. **Gold-latent recon overstates generative quality.** In `TOKEN-EFF.md`
   (synthetic arithmetic, own 1-layer encoder, same K=2x64, position-MLP
   decoder `TOKEN-EFF.md:19-22`), gold-latent BPB 0.087 vs predicted-latent
   BPB 1.615 at 800k backbone tokens (`TOKEN-EFF.md:34,65-69`). The honest
   readout decodes *predicted* latents, and templated text inflates gold
   recon vs real paragraphs (10.6% top-1, `TOKEN-EFF.md:87-89`).

Corollary (data-processing): every E0 (mean-pool) decoder input is a
function of pooled768, so no K or width sweep on E0 can exceed the pooled768
ceiling by more than decoder strength buys. K/width at fixed mean-pool is
a predicted-flat control, not a contender. The load-bearing variables are
pooling (order-preserving encoder) and decoder class.

## 2. Primaries (verified)

- **Coconut** — Hao et al., arXiv:2412.06769: last hidden state fed back as
  the next input embedding; continuous thoughts encode multiple alternative
  next steps (BFS vs CoT's committed path). No verbatim-decodability claim:
  the latent is a planning state, and Coconut still loses on GSM8k-type
  tasks. Direct analogue of our split verdict (next-step AUC pass,
  recon fail): a latent can carry next-step content without carrying tokens.
- **BLT** — Pagnoni et al., arXiv:2412.09871: entropy-based byte patches
  with a *local autoregressive module* + global module; matches/beats BPE
  only at >= ~1B params / 2.5-3x compute-optimal bytes
  (`RESEARCH50-tokenizer-beyond.md:172-190`). Token identity survives
  because the local module is autoregressive, not a position MLP.
- **MegaByte** — Yu et al., arXiv:2305.07185: fixed patch-8 multiscale
  transformer, local + global. Same lesson: within-patch order is modeled
  explicitly by a local transformer.
- **H-Net (Dynamic Chunking)** — Hwang et al., arXiv:2507.07955: learned,
  content-based chunking between hierarchy levels replaces fixed/mean
  pooling end-to-end. The direct precedent for testing learned-query /
  chunked pooling instead of mean-pool.
- Internal primary: `StepJepaHead` (`src/dormouse_train/model/step_jepa.py:
  61-64,139-142`) — K=2, d=64 fixed; `encode` = linear + slot bias on the
  mean vector, per-slot LayerNorm (`_unit`, removes slot magnitude).

## 3. The sweep (small, shared collect)

One shared collect (existing protocol: seed 7, 96 rows, 70/30 row split,
frozen backbone; cache per-token hiddens for filtered pieces, ~1,382 x 69 x
768 fp32 ~ 0.3 GB — recompute pooled from cache, do not re-run the 1,106 s
collect per arm). Three binary factors, run in stages:

**Encoders (pooling)**
- E0: mean-pool -> linear to K x d (production `StepJepaHead.encode`). Control.
- E2: chunked mean-pool — split the paragraph into K contiguous chunks,
  mean-pool each chunk -> slot k. Zero learned params; preserves coarse
  order. Cheapest decisive test of "is it the pooling?"
- E1: learned-query attention pooling — K learned queries cross-attend over
  all in-paragraph token hiddens (with positions). The H-Net-form encoder;
  run only if E2 shows any signal (E2 passing kills the need for E1 at
  probe scale; E2 failing with E0 flat motivates E1 as the last encoder).

**Widths** (per encoder): K in {2, 4, 8, 16} at d=64; plus one width probe
K=8, d in {128} (=1024 dims, above pooled768 only meaningful for E1/E2).
Tokens/slot and storage vs the 69.3-tok / 245.7-B filtered paragraph:

| K x d | dims | tok/slot | fp16 B/para | seq pos vs ctx256 |
|---|---:|---:|---:|---:|
| 2x64 (measured) | 128 | 34.6 | 256 | 128x |
| 4x64 | 256 | 17.3 | 512 | 64x |
| 8x64 | 512 | 8.7 | 1,024 | 32x |
| 8x128 | 1,024 | 8.7 | 2,048 | 32x |
| 16x64 | 1,024 | 4.3 | 2,048 | 16x |

**Decoders (capacity)**
- D0: position-conditioned MLP (existing probe, 256 hidden). Cheap form.
- D1: cross-attention decoder — each output position (pos features as
  query) attends to the K slots. AR-free but content-addressed; isolates
  "decoder can't address slots" from "slots lack the info".
- D2: within-paragraph autoregressive tiny decoder (2L/192, teacher-forced;
  the BLT/MegaByte local-module analogue). Upper bound only; its cost
  spends the compression (Amdahl decoder fraction -> token-arm cost,
  `LATENT-COMPRESS.md:153-158`). Run only in the toy stage, on survivors.

**Stage A (probe grid, ~1-1.5 CPU-h labelled):** {E0,E2} x K{2,8} x {D0,D1}
= 8 cells, plus controls pooled768 x {D0,D1} and E0-K16xD1 (flat-check).
Same splits, seeds (head 20261211-equivalent per encoder, probe 4321),
top-256 token classifier and top-100 next-step probes as measured.

**Stage B (toy, survivors only):** equal-wall (300 s/arm, not 30 s — the
30 s toy ran 25 vs 37 steps and is implementation-bound,
`LATENT-COMPRESS.md:123-136`) latent LM with the surviving encoder/decoder
vs token LM, top-2048 toy vocab, held-out BPB-equivalent. Report both
wall-matched and target-token-matched numbers.

## 4. Pre-registered gates (all must pass; no post-hoc threshold moves)

- **G-recon:** token top-1 >= 30% (top-256, position-conditioned, D0 or D1)
  on the same split. Majority baseline 3.1%. Report top-5 and bag AP too.
- **G-next:** next-paragraph AUC >= 0.688 (no regression vs K=2x64) AND
  latent-linear AP >= 0.80 x ctx256-linear AP, at the cell's own tok/slot.
  AP alone is insufficient (persist256 AP 0.135 beats latent AP 0.105 while
  losing AUC decisively, `LATENT-COMPRESS.md:87-93`): also report
  AUC-excess ratio vs persist256.
- **G-pred:** predicted-latent decode (one-step predictor roll, then
  decode next paragraph) token top-1 and BPB reported alongside gold;
  a cell whose gold passes but predicted BPB is > 0.5 worse than the
  token arm does not count as passing (the `TOKEN-EFF.md` gold/pred gap
  is 1.615 vs 0.087 BPB — gold-only gates are banned).
- **G-toy:** Stage-B held-out BPB-equivalent delta <= +0.05 vs token arm
  at equal wall (vs +0.44 measured for K=2x64 D0-class, `LATENT-COMPRESS.md:128`).
- **G-compress (reported, not gated per cell):** tok/slot and Amdahl
  end-to-end at E=1 epoch with the *actual* decoder fraction. At K=8 the
  position ratio is 8.7 tok/slot, not 34.6 — quote the cell's own number.

## 5. Decision tree

| outcome | verdict |
|---|---|
| E0 flat across K (expected) and E2/D1 < 30% | Mean-pool AND cheap pooling both dead; paragraph latent as token replacement is dead at K<=16. Run E1 once; if also < 30%, line stays auxiliary-only (StepJEPA use). |
| E2 or E1 >= 30% recon + G-next + G-pred pass | Pooling was the defect. Proceed to Stage B; encoder form (chunked vs learned-query) chosen by toy BPB. |
| Recon passes, next-step AUC regresses (< 0.688) | Latent became storage, not predictor: usable as compression with D2-class decoder only; re-run Amdahl before any speedup claim. |
| Only D2 (AR) passes recon | BLT/MegaByte regime: local AR module required. Compression claim survives only if Stage-B wall still wins after charging decoder cost; expect ~1x (`LATENT-COMPRESS.md:156-158`). |
| Gold passes, G-pred fails | Same failure as TOKEN-EFF L1: predictor, not encoder, is the binding constraint. Next experiment is predictor training, not more K. |

Stopping rule: if Stage A shows E0-K16xD1 within 2 pts of E0-K2xD0 top-1
(flat, as pooled768 predicts), do not fund any further E0 width arms.

## 6. Confounds kept visible

Backbone saw this corpus family (probe-held-out only, absolute APs
optimistic; cross-representation comparisons share the backbone).
Single backbone/head seed in Stage A; surviving cell gets a second head
seed before Stage B. Chunked pooling (E2) changes effective paragraph
length distribution across K — report per-K filtered lengths. Per-slot
LayerNorm removes magnitude; E1 keeps it optional (flag, default on to
match production). Wall times under parallel load are indicative only;
quality metrics unaffected (precedent `LATENT-COMPRESS.md:6-7`).

Reproduction anchor for Stage A (new tool, extends
`tools/latent_compress_proto.py` probes; collect cached):
`CUDA_VISIBLE_DEVICES= .venv/bin/python tools/latent_compress_proto.py
--steps 24` then the grid above against `research/latent-compress-results.json`
baselines (top-1 0.106, next AUC 0.688, tok/slot 34.6 filtered).

# Latent-step compression pretraining: measured at tiny scale, verdict negative for verbatim reconstruction

**Date:** 2026-12-11. CPU only (GPU at 100% per `nvidia-smi` at start; no queue wait needed).
New files only, no `src/` edits, no commit: `tools/latent_compress_proto.py`,
`research/latent-compress-results.json` (raw numbers), this report.
Machine load was ~50 (parallel agents) throughout, so wall times below are
load-contaminated; probe quality metrics are not.

**Bottom line:** 2 slots × 64 per paragraph give 29.6 tokens/slot raw
(34.6 filtered) of sequence-position compression, and the slot latent carries
next-paragraph content ranking better than a 256-token hidden-context probe
(macro AUC 0.688 vs 0.606). But position-conditioned token reconstruction
from the same latent is 10.6% top-1 (gate <30% = detail loss), and the
equal-wall-clock toy latent LM is +0.44 BPB worse than the token LM. The
29.6× position ratio collapses to ≤3.1× end-to-end at one epoch under
Amdahl (encoder forward + decoder still touch every token) even granting a
lossless decoder that the probes say does not exist at K=2×64. **Latent-step
pretraining as specified (frozen mean-pool, K=2×64, cheap decoder) is not
viable as a token replacement. It remains viable as an auxiliary predictive
signal (the StepJEPA use), where next-step content is the target.**

## 1. Level 1 protocol (compression measurement)

- Encoder: frozen `runs/cont_v1_init.pt` in `step_jepa_b2_arm` config with
  `step_jepa_weight=0` (3 `head.*` keys missing on load, unused by `_hidden`),
  plus one freshly seeded production `StepJepaHead`
  (`torch.manual_seed(20261211)`, K=2×64, per-vector LayerNorm), exactly the
  `tools/jepa_para_diag.py` pattern. Mean-pool of `_hidden` per raw paragraph
  piece (blank-line separators, split at `<|end|>`, as in that diag).
- Corpus: `data-pretrain-bound/train.bin` (319,775,678 uint16 tokens;
  `heldout.bin` is **0 bytes** on disk, verified in-script). Windows
  `TokenBin.batch(step, 4, 1024, seed=7)`, 24 steps = 96 rows = 98,304 slice
  tokens. Probe split by row group: first 70% rows train probes, last 30%
  test. This is held-out for the probes only; the backbone was pretrained
  on this corpus family, so absolute probe APs are optimistic vs a fresh
  corpus. Comparisons between representations share the same backbone.
- Pairs: consecutive filtered (≥8 tokens) paragraphs in the same row/run:
  1,179 pairs (895 train / 284 test). Labels scored on test: 75 of top-100.
- Content words: token ids whose decoded text is alphabetic, ≥3 chars, not
  in a 100-word stop list, top-100 by frequency in train paragraphs only.
- Probes (torch, no sklearn in venv): linear logistic and 2-layer MLP,
  standardized features, BCE with clipped pos-weight, 350 full-batch Adam
  epochs (token classifier: minibatch, 6 epochs). Metrics: macro AP/AUC/F1
  over labels with ≥1 pos and ≥1 neg in test; chance AP = prevalence 0.0206.

## 2. Compression ratio (measured)

| quantity | value |
|---|---:|
| raw pieces | 1,634 (mean 59.2 tok, median 34) |
| filtered pieces (≥8 tok) | 1,382 (mean 69.3 tok, median 44) |
| pair-current length mean | 58.6 tok |
| **tokens/slot, raw (production segmentation)** | **29.6** |
| tokens/slot, filtered | 34.6 |
| bytes/paragraph (filtered, decoded) | 245.7 B (122.9 B/slot) |
| sequence positions vs last-256 context | 128× (256 → 2 slots) |
| consecutive slot cosdist (filtered) | 0.0191 (random pairs 0.0735; cf. raw-paragraph 0.0277 in `research/JEPA-PARA-DIAG.md:94`, short pieces included there) |
| storage: fp16 slots 256 B/para vs text 245.7 B/para | **1.04× — no storage compression** |
| storage: int8 slots 128 B/para | 0.52× text bytes |

Sequence-position compression ≠ storage compression at K=2×64 for
~59-token paragraphs: fp16 latents are larger than the text they replace.

## 3. Next-step prediction probes (predict next paragraph's top-100 content presence)

Input windows: latent/pooled see the current paragraph only (mean 58.6 tok);
ctx256/bag256/persist see up to the last 256 tokens before the next
paragraph (includes the current paragraph). Latent is thus the
input-disadvantaged arm.

| probe input | probe | macro AP | macro AUC | macro F1 |
|---|---|---:|---:|---:|
| **latent128 (2×64 slots)** | linear | **0.1047** | **0.6879** | 0.0748 |
| latent128 | MLP | 0.1086 | 0.6930 | 0.0665 |
| pooled768 current (diagnostic) | linear | 0.0801 | 0.6555 | 0.0538 |
| pooled768 current | MLP | 0.1291 | 0.6806 | 0.0699 |
| ctx256 hidden768 | linear | 0.0579 | 0.6060 | 0.0414 |
| ctx256 hidden768 | MLP | 0.0660 | 0.6243 | 0.0303 |
| bag256 (top-100 presence) | linear | 0.0458 | 0.5692 | 0.0322 |
| bag256 | MLP | 0.0719 | 0.6104 | 0.0068 |
| persist256 (bag256 as raw score) | — | 0.1352 | 0.6017 | 0.1566 |

- **Pre-stated gate (script): PASS.** Latent-linear AP / ctx256-hidden-linear
  AP = 0.1047/0.0579 = **1.81×** (≥0.80 required) at 29.6–34.6 tok/slot
  (≥20 required). AUC-excess ratio (AUC−0.5): 1.77×. Latent also beats
  ctx256 on MLP-vs-MLP AP (0.1086 vs 0.0660).
- **Strongest context baseline caveat:** lexical persistence
  (content word present in last 256 tokens → predict present next) has
  *higher AP* than the latent probe (0.1352 vs 0.1047, ratio 0.77×, just
  under the 0.80 line) but much lower AUC (0.602 vs 0.688). Binary-score AP
  rewards the top tied group; ranking quality (AUC) favours the latent
  decisively. Against trained bag256 probes the latent wins on both metrics
  (AP ratio vs bag256-MLP 1.46×).
- Slot bottleneck cost: pooled768-MLP AP 0.1291 vs latent-MLP 0.1086 (−16%);
  at linear level latent ≥ pooled (noise-level difference). Most of the
  next-step signal survives the 768→128 random-projection + unit-norm.

## 4. Reconstruction fidelity (the binding constraint)

| probe | latent128 | pooled768 | chance/majority |
|---|---:|---:|---:|
| same-paragraph top-100 bag AP (linear / MLP) | 0.205 / 0.219 | 0.230 / 0.241 | prevalence ≈0.02 |
| same-paragraph bag AUC (linear / MLP) | 0.787 / 0.804 | 0.787 / 0.808 | 0.5 |
| token top-1 (position-conditioned → top-256 id), linear / MLP | **0.1065 / 0.1064** | 0.0913 / 0.1073 | majority 0.0314 |
| token top-5, MLP | 0.3525 | 0.3449 | — |

Topic/content presence survives mean-pooling (bag AP ≈ 88–91% of pooled768,
AUC equal). Token identity does not: 10.6% top-1 over a 256-token vocab,
position-conditioned, and pooled768 is no better — the bottleneck is
mean-pooling itself (order and per-token identity averaged away), not the
slot projection. **Gate: 10.6% < 30% → at K=2×64 per paragraph the latent
level loses too much detail for LM pretraining with a reconstructing decoder.**
A decoder would need within-paragraph autoregression or far larger K, both
of which surrender the position compression that motivated the arm.

## 5. Level 2 toy A/B (equal wall clock, CPU, toy scale)

2-layer/192-wide causal transformers, top-2048 toy vocab (OOV ignored in
loss and in byte denominator), 30 s wall-clock training budget per arm
(measured 30.8 s / 30.5 s). BPB-equivalent = Σ target NLL (bits) ÷ target
bytes, held-out rows.

| arm | steps | target tokens seen | held-out BPB-equiv | NLL/token |
|---|---:|---:|---:|---:|
| T token LM (next-token) | 37 | 87,352 | **2.810** | 5.61 nats |
| L latent LM (next-paragraph tokens from latent context + position embedding) | 25 | 16,414 | 3.252 | 6.36 nats |

L is +0.44 BPB (+16%) worse at equal wall clock. Honest caveats, in order of
importance: (1) L's decoder cannot condition on earlier tokens of the target
paragraph — intrinsic to the cheap-decoder design and consistent with the
10.6% reconstruction ceiling; (2) L's harness is Python-loop heavy
(5.3× fewer target tokens/s), so part of the gap is implementation, not
concept; (3) L reuses precomputed Level-1 latents (encoder cost excluded —
see §6); (4) both BPBs are far from production quality (uniform over 2048 ≈
3.8 BPB at these bytes/token). The toy supports §4's conclusion directionally;
it does not measure a production compute-per-byte ratio.

## 6. Multiplier accounting (end-to-end, measured vs projected)

Throughput anchor: median **25,344 tok/s** bare (`runs/train138m` journal,
`research/NEXT-MODEL-DATA.md:214`: 25,343.9, n=145,486). Wall formula:
`hours = tokens ÷ 25,344 ÷ 3600`. Literal 1T tokens = 10,960 h = **456.7 d**.

| lever | factor | status | basis |
|---|---:|---|---|
| vocab64 fertility | ×0.8899 tokens/byte → **1.124×** for fixed bytes | MEASURED (headline) | `research/TOKENIZER-64K-DECISION.md:85` (−11.01%); pure-vocab part is −4.52% → 1.047×, remainder corpus-match (`:99-105`) |
| dedup MinHash (pretrain) | — | **PENDING, excluded** | only agent-synthetic keep-rates measured (sort 18.9%, edit 3.0% of submitted tokens, `research/BEST-DATA.md:209`); not transferable to web pretrain. Pretrain cross-source merge cost unmeasured (`BEST-DATA.md:417`). Also a quality-per-token effect, not tok/s |
| fp4 backward | kernel 1.89× (dX+dW GEMMs); step ≤1.45× Amdahl | **PENDING end-to-end, excluded from measured product** | GEMM microbench `research/SPEED-LEVERS-FINAL.md:24-26`; backward = 66% of step (`:12`) → Amdahl bound 1/(0.34+0.66/1.89)=1.45×; step ceiling there needs an unwritten Triton kernel (`:30-33`). Scenario below uses 1.30× as a labelled assumption inside the bound |
| adaptive passes | — | **PENDING, excluded** | `tools/adaptive_loop_proto.py` exists; no measured pretrain tok/s multiplier found in repo |
| latent positions | **29.6 tok/slot raw** (34.6 filtered) | MEASURED positions; end-to-end PROJECTED (next row) | this report §2 |
| latent end-to-end compute | 3.11× (E=1) … 6.98× (E=4) … 11.9× ceiling (E→∞) | PROJECTED, Amdahl (below) | encoder forward = 171/717 ms = 0.238 of a training step (`SPEED-LEVERS-FINAL.md:9-14`); decoder fraction 0.05 is a labelled assumption |

Latent Amdahl (per-epoch cost fraction of the token arm):
`cost = 0.238/E + 1/29.6 + 0.05`, E = epochs over precomputed latents.
E=1: 0.322 → 3.11×. E=4: 0.143 → 6.98×. E→∞: 0.084 → 11.9×.
The 0.05 decoder term assumes a cheap non-autoregressive head; §4–5 show
such a head's output quality is inadequate, and an autoregressive decoder
pushes its fraction toward the token arm's cost (gain → ~1×).

**Measured-only product (honest speedup): 1.124×** (vocab, fixed byte
coverage). Dedup, fp4-backward e2e, adaptive passes and latent compute are
all excluded — pending or projected, not measured end-to-end.
Position-count product (vocab × latent slots) is 33.3×, but that is not a
wall-clock speedup: encoder and decoder still touch every token.

| scenario (1T old-token-equivalent bytes) | product | wall |
|---|---:|---:|
| bare anchor, literal 1T tokens | 1.00× | 456.7 d |
| measured-only (vocab64) | 1.124× | 406 d |
| projected, no latent (vocab × fp4 1.30 assumed) | 1.46× | 313 d |
| projected stack, E=1 (× latent 3.11, fp4 1.30) | 4.53× | 101 d |
| projected stack, E=4 (× latent 6.98, fp4 1.30) | 10.2× | 45 d |
| projected stack, latent E=1, no fp4 | 3.50× | 131 d |

**Honest range: 406 d measured-only; 45–131 d projected-if-quality-held.**
Quality does not hold for verbatim reconstruction (§4: 10.6% ≪ 30%; §5:
+0.44 BPB toy), so the latent rows of that range must not be quoted as
available. The defensible planning number today is 406 d (measured) to
313 d (if fp4 backward lands at the assumed 1.30×), i.e. 1T-token-equiv
training on one GPU is a ~1-year project, not a ~1-month one.

## 7. Verdict and caveats

- Compression gate (task terms): **pass** — latent-linear AP 1.81×
  ctx256-hidden-linear at 29.6 tok/slot. Against the strongest lexical
  baseline (persist256 AP) the latent is at 0.77× AP but 1.85× AUC-excess:
  ranking content is carried, hard top-group precision is not fully.
- Reconstruction gate: **fail** — token top-1 10.6% < 30% (pooled768 same;
  mean-pooling is the bottleneck). Latent pretraining with a reconstructing
  decoder at K=2×64/paragraph loses the detail an LM is trained to model.
- Toy A/B: latent arm +0.44 BPB at equal wall clock (implementation- and
  design-confounded, §5 caveats); compute-per-byte does **not** drop ~10×
  end-to-end under any honest accounting (≤3.1× at E=1 even granting a
  lossless cheap decoder).
- Caveats: probe-held-out only (backbone saw this corpus family); one
  backbone, one head seed, one corpus; row-edge paragraphs included;
  probe epochs fixed (350) without a tuning sweep; toy arms are
  implementation-bound. None of these plausibly reverses the reconstruction
  gap (10.6% vs a 30% gate, pooled768 upper bound also 10.7%).

Next step if this line continues: larger K per paragraph and/or
within-paragraph autoregressive decoding, measured against the same two
gates — accepting that both moves spend the compression they were meant to
bank. Meanwhile the measured next-step AUC advantage (0.688 vs 0.606 ctx256)
supports latent prediction as an auxiliary objective, not as the training
sequence.

## 8. Reproduction

```
cd /home/sehaxe/dormouse2/train
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/latent_compress_proto.py --steps 24 --toy-seconds 30
```

Wall: 1,801 s in-script under load ~50 (collect 1,106 s). Output:
`research/latent-compress-results.json` + one `LATENT_JSON` line.

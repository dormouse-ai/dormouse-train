# Token-efficiency frontier: token LM vs latent-step vs hybrid (synthetic, CPU)

**Pre-registered claims.** C1 compute: at equal backbone tokens, latent-step logic > token LM
(gate: L1 hops3-random ≥ T0+15pts at 800k). C2 data: at equal unique bytes, latent decoder BPB
comparable (measure gap, no threshold). C3 curriculum: token-first-20% then latent ≥ max(T0,L1)
logic AND BPB ≤ T0+0.1 at equal backbone tokens. Principle rule (amendment): compositional acc
within 15pts of random-split acc AND ≥15pts above rote baseline (max(copy-init, train-mode-answer)
= 5.0% here) ⇒ "understands principle"; equal collapse everywhere ⇒ claim fails at this scale.

**Setup.** Corpus: arithmetic word-problem chains (init state, per-hop update+state statements,
query, answer; hops≤3 train). Train pool 8,000 docs = 1.174 MB (avg 146.7 B/doc), seed 11.
Byte-level tokens (byte+1, PAD=0, vocab 257). Train names A–H (Ana…Hana), all train numbers <50
(totals 10–49). Random heldout: same names/numbers, hops 1–3 (h2/h3 n≈300 each). Compositional
heldout: unseen names I–P (Ivy…Pia), numbers 50–99, same templates, hops 2–3; plus hops4
(train names/numbers, unseen hop count, n=300). Counterfactual: first update number changed
(400/400 answers changed, recomputed states). 10%-bytes regime: first 800 docs (0.117 MB).
Backbone (all arms): identical 3-layer d128 CausalStack, 595,072 params exactly matched.
T0: embedding+stack+LM head (661,121 total), batch 32 docs. L1 (from-scratch encoder, no
pretrained backbone used): 1-layer d64 byte encoder per statement, mean-pool → K=2×64 slots
(per-slot LayerNorm) → stack over statement latents; losses = decoder CE from gold latents +
0.5·decoder CE from predicted latents + 2.0·next-latent MSE (stop-grad targets). Decoder:
position-conditioned MLP (no autoregression, per LATENT-COMPRESS cheap-decoder protocol).
Total L1 808,193 (encoder 58,240 + decoder 121,729 extra, reported separately). H1: T0 for first
20% of backbone budget, stack weights copied into fresh L1 (fresh encoder/decoder; token
embedding/head discarded) for remaining 80%. Counting: backbone_tokens = non-pad stack positions
(T0 bytes; L1 statements); all_module_tokens adds encoder byte positions + decoder positions
(gold+pred) for latent arms, = backbone for T0. Single seed per arm.

## Frontier table (full pool 1.174 MB unless pct10; BPB = bits/byte, same target set)

| arm@budget | backbone tok | all-module tok | unique B | train s | BPB gold | BPB pred | rand h2/h3 % | cf % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T0@800k | 800,464 | 800,464 | 581,932 | 1421 | 0.313 | — | 2.3 / 2.7 | 2.8 |
| L1@800k | 800,364 | 46,853,293 | 1,173,683 | 2765 | 0.087 | 1.615 | 4.3 / 5.7 | 3.8 |
| H1@800k | 800,396 | 37,458,106 | 1,173,683 | 1461 | 0.049 | 2.810 | 4.0 / 7.0 | 3.8 |
| T0@200k | 201,390 | 201,390 | 184,006 | 73 | 1.596 | — | 0.0 / 0.0 | 0.0 |
| L1@200k | 200,564 | 11,742,490 | 1,143,796 | 695 | 0.356 | 2.060 | 3.3 / 2.7 | 2.8 |
| H1@200k | 200,454 | 9,333,595 | 1,109,120 | 183 | 0.490 | 2.209 | 5.0 / 3.7 | 3.5 |
| T0@200k pct10 | 201,510 | 201,510 | 95,954 | 32 | 1.603 | — | 0.0 / 0.0 | 0.0 |
| L1@200k pct10 | 200,262 | 11,709,196 | 116,657 | 207 | 0.400 | 1.838 | 3.3 / 2.7 | 2.8 |
| H1@200k pct10 | 200,180 | 9,248,193 | 116,657 | 242 | 0.479 | 2.692 | 2.7 / 3.0 | 3.0 |

## Compositional table (logic acc %; rote baseline comp = 5.0%)

| arm@budget | rand h2 | rand h3 | comp h2 | comp h3 | hops4 |
|---|---:|---:|---:|---:|---:|
| T0@800k | 2.3 | 2.7 | 0.0 | 0.0 | 0.7 |
| L1@800k | 4.3 | 5.7 | 0.0 | 0.0 | 3.0 |
| H1@800k | 4.0 | 7.0 | 0.0 | 0.0 | 3.3 |
| T0@200k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| L1@200k | 3.3 | 2.7 | 0.0 | 0.0 | 5.0 |
| H1@200k | 5.0 | 3.7 | 0.0 | 0.0 | 4.3 |
| T0/L1/H1 pct10@200k | 0.0/3.3/2.7 | 0.0/2.7/3.0 | 0.0 | 0.0 | 0.0/5.0/4.3 |

Principle rule: comp−rote = −5.0pts for every arm (need ≥+15) ⇒ **principle claim fails for all
arms at this scale; all arms collapse equally (0.0%) on the compositional split.** The
within-15pts-of-random clause passes vacuously (random acc itself ≤7%). 10%-bytes variants match
full-pool accuracies (all near floor), so no data-regime rescues compositional transfer.

## Verdicts

- **C1 FAIL.** L1@800k hops3-random 5.7% vs T0 2.7% = **+3.0pts** (hops2: +2.0pts); gate +15pts.
  Both near chance (40 train answers ⇒ ~2.5%). At equal backbone tokens latent steps do not buy
  the claimed logic advantage at this scale/batch regime.
- **C2 measured gap.** Equal unique bytes (pct10, ~0.10–0.12 MB, 200k backbone tok): T0 BPB 1.603
  vs L1 gold-latent 0.400 (**−1.20 BPB**, latent better) but L1 predicted-latent 1.838 (**+0.24
  BPB worse**). Full-pool cross-check: L1@200k (1.144 MB unique) gold 0.356/pred 2.060 vs T0@800k
  (0.582 MB unique) 0.313. The generative (predicted-latent) number is the honest language-quality
  readout; gold-latent decoding autoencodes statements the encoder just saw.
- **C3 PASS on gate arithmetic, null in substance.** H1@800k hops3 7.0% ≥ max(T0,L1)=5.7% and
  gold BPB 0.049 ≤ T0+0.1. But margins are ~1σ (n=300, σ≈1.3pts) at near-chance levels, and H1
  predicted BPB (2.810) is far worse than L1 (1.615): the curriculum did not preserve generative
  latent prediction. Do not quote C3 as a curriculum effect.
- **Multiplier (ESTIMATE, conditional on C1): not bankable.** Position arithmetic: 800k backbone
  tokens = 800,000/146.7 ≈ 5,453 T0 doc-exposures vs ≈800,000/7.3 ≈ 109,000 L1 doc-exposures
  (≈20× exposures/backbone-token). Quality at matched logic was never reached (C1 gate missed by
  12pts), so the quality-adjusted multiplier is **1.0× measured**; the 20× position ratio is an
  upper-bound accounting identity, not a speedup. Wall frontier concurs: L1@800k all-module tokens
  46.9M vs T0 0.80M; latent arm train wall 2765s vs T0 1421s under load (see caveat).

## Confounds

Encoder is from-scratch (arm = L1-scratch); no pretrained-encoder leakage, nothing counts from a
pretrained arm. Optimizer steps differ by design at equal backbone tokens (T0@800k 171 steps vs
L1 1187 vs H1 945): batch_docs 32 vs 96 chosen for CPU throughput; steps are reported so the
confound is visible, not hidden. T0 logic is near chance throughout, so C1/C3 gaps are measured
at the floor; a better-trained T0 could only widen C1's failure. Templated synthetic text makes
gold reconstruction far easier than real text (cf. LATENT-COMPRESS.md: 10.6% token top-1 on real
paragraphs at same K=2×64) — L1 gold BPB 0.087 must not be extrapolated. Single seed; counterfactual
accuracies track random-split accuracies (cf ≈ rand h3), no number-sensitivity beyond chance.
Wall times are load-contaminated: machine load rose 5→99→27 during the run (parallel agents);
quality metrics unaffected, wall frontier indicative only.

## Reproduction

```
cd /home/sehaxe/dormouse2/train
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/token_eff_proto.py --threads 8 --budgets 200000,800000 \
  --pool-docs 8000 --batch-t0 32 --batch-l1 96 --include-10pct --pct-budget 200000 \
  --eval-n 300 --bpb-n 300 --out /tmp/opencode/token-eff-results.json
```

Device CPU only (8 threads). Full 9-arm run wall 7,630s under load 27–99 (train-only sum
≈6,900s); pilot at load ~5 ran 20k/60k arms in ~25–65s each. Raw per-arm JSON printed as
`ARM_JSON` lines and saved to the `--out` path (kept outside repo per new-files-only scope).
Files: `tools/token_eff_proto.py`, this report. No `src/` edits, no commit.

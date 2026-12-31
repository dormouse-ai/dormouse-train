# R21 — Data quality filtering, measured: design our filter A/B at fixed tokens

Date: 2026-12-13. Researcher R21 spec sheet. Docs only — no training run here.
Inputs: `EFFICIENCY-BUDGET.md` (ledger row #2, §6 falsification #2), `BEST-DATA.md`
§3.1 (candidate table), `DEDUP-AB.md` (dedup measured ×1.0 on hard15), primaries
FineWeb/FineWeb-Edu (arXiv:2406.17557v2), DCLM (arXiv:2406.11794v4), RedPajama-V2
card (Weber et al., arXiv:2411.12372). Labels: **MEASURED** (primary or repo
journal) / **PUBLISHED** (paper/card, this session) / **ESTIMATE** (my arithmetic,
labelled where it appears).

## 0. Thesis (bold, falsifiable)

**Filter, don't dedup again.** Dedup is banked ×1.0 on hard15 because the
duplicate mass there is 0.82% of tokens (`DEDUP-AB.md:41-44,110-114`, MEASURED).
Quality filtering is a different lever with a different mass: at fixed tokens it
*replaces* the bottom ~90% of a raw pool with the top decile, so ~90% of arm
tokens change provenance instead of 0.83%. That is why dedup's null result says
nothing about filtering.

> **Thesis: top-decile educational filtering of a raw Common Crawl pool, at
> fixed 32.8M tokens, beats the unfiltered pool by −0.02 to −0.06 BPB on an
> educational heldout at 4000 steps (×1.3–1.5 effective tokens) — ESTIMATE,
> derived in §3. If the decisive A/B in §4 fails its gate, row #2 of
> `EFFICIENCY-BUDGET.md` collapses to ×1.0 and the plausible central product
> falls ×2.24 → ×1.87 (arithmetic in §5).**

Critical scope consequence: hard15 rows are already upstream-filtered
(FineWeb-Edu-dedup family, DCLM, Stack-dedup per `DEDUP-AB.md:20-21`), so
re-filtering hard15 would repeat the dedup null by construction. The decisive
test must run on a **raw, unfiltered pool** (§4.1), not on hard15.

## 1. What the primaries actually measured

### 1.1 FineWeb-Edu classifier (Penedo et al. 2024, MEASURED in paper)

- Recipe: Llama-3-70B-Instruct scores 460k FineWeb pages 0–5 on an additive
  educational scale (grade/middle-school focus); linear head on frozen
  Snowflake-arctic-embed-m embeddings, 410k train / 50k val, **F1 82%** on val;
  threshold **≥3 keeps 1.3T of 15T tokens (8.7%, removes 92%)**. Applying the
  classifier to 15T cost **6,000 H100-h** in the paper.
- Effect at fixed tokens, 1.71B model / 350B tokens: **MMLU 33% → 37%
  (+12% relative), ARC 46% → 57% (+24% relative)** vs unfiltered FineWeb;
  FineWeb-Edu beat every open dataset compared on the aggregate. Paper also
  reports matching Matrix's MMLU with ~10× fewer tokens (38B vs 300B) — that is
  vs a *different* dataset, not a filtering multiplier; do not bank it as one.
- Distribution cost (load-bearing for our gate): FineWeb-Edu models have
  *higher* perplexity than FineWeb models on broad web (C4, Dolma-CC,
  Twitter/Reddit/4chan Paloma domains) and lower on Wikipedia/academic/code
  domains (paper §4.2, Fig. 12). Filtering narrows distribution. A single
  broad-heldout BPB gate can therefore read null or negative while knowledge
  improves — §4.3 uses a dual heldout for exactly this reason.
- Ablation scale in paper: 28B-token runs for heuristic filters (3 chosen
  filters remove ~22% of tokens, aggregate +~1%; terminal-punctuation alone
  removes ~30%), 350B-token confirmations, 2 seeds per variant (different
  data sample + init), ~2M tokens/batch. Our §4 mirrors the 2-seeds-minimum
  and fixed-token design, at 191M scale.
- Global MinHash dedup in the same paper: little/no improvement, and the
  iteratively-kept 10% of an old crawl was *worse* than the removed 90%;
  per-crawl dedup matched RefinedWeb. Independent corroboration of our
  banked dedup ×1.0: dedup is saturated upstream, filtering is not.

### 1.2 DCLM model-based filtering (Li et al. 2024, MEASURED in paper)

- Recipe: fastText binary classifier, positives = OpenHermes-2.5 +
  high-score r/ELI5 (~400k docs balanced with random RefinedWeb-reproduction
  negatives), keep **top 10%** of the pool. Top-10% beat top-15% and top-20%
  on Core and MMLU at 7B-1x (MMLU 29.2 vs 27.2 vs 24.2).
- Effect at fixed tokens: 1B-1x scale, fastText OH-2.5+ELI5 **Core 30.2 vs
  RefinedWeb reproduction 27.5** (+2.7 pts), Extended 15.4 vs 14.6. Perplexity
  filtering was second (29.0/15.0); PageRank worst (26.1). Positive-set
  choice matters more than threshold permissiveness: OH-2.5+ELI5 beat
  Wikipedia positives by +5.3 Core pts at 7B-1x (41.0 vs 35.7).
- Scaled result: DCLM-Baseline 7B/2.6T tokens, MMLU 64% (paper abstract:
  +6.6 pts over MAP-Neo at 40% less compute; comparable to Llama-3-8B MMLU at
  6.6× less compute). Again: vs other recipes, not a clean ×N-token scalar.
- License/access for us (from `BEST-DATA.md:142`): CC-BY-4.0 card but
  research-use-only wording; one unauthenticated fetch returned 401
  (MEASURED there). Filter *recipe* is reusable; pool access must be proven
  at build (§4 fallback).

### 1.3 RedPajama-V2 quality signals (Together card, PUBLISHED — no ablation)

- 100B+ docs from 84 CC snapshots via CCNet; 30B docs carry 40+ quality
  signals; 20.8B docs deduplicated (Bloom-filter duplicate *ids* shipped,
  duplicates marked not removed). Signals: CCNet perplexity head/middle/tail
  bucket + language score; importance-resampling log-ratios (Books,
  OpenWebText, Wikipedia references); fastText scores (`ml_wikiref`,
  `ml_palm`, `ml_wikipedia`); heuristic ratios (symbol-to-word, frac caps,
  dupe n-gram fractions 5–10, stopword fraction, mean word length...);
  MinHash signatures at Jaccard 0.7/0.8/0.9/1.0.
- **No controlled downstream ablation vs FineWeb-Edu/DCLM exists in the
  primary** (`BEST-DATA.md:144` searched, none found). RPJ-V2 is a signal
  catalogue, not evidence. Correct use for us: feature source for an
  exploratory arm C (§4.2) and cheap pre-filters (Gopher rules are spelled
  out on the card), never a banked quality claim. License weakest in the
  table: CommonCrawl Terms only, no data license grant.

### 1.4 Cross-checks already in repo (PUBLISHED via BEST-DATA)

- SmolLM2 350B ablation at 1.7B: FineWeb-Edu best on educational benchmarks
  (MMLU 37.5, ARC 57.5); DCLM best on HellaSwag/CSQA (62.3/40.1) — the two
  filters are complementary, neither dominates (`BEST-DATA.md:141-142`).
- Nemotron-CC HQ subset: +5.6 MMLU over DCLM at same tokens, 8B/1T
  (`BEST-DATA.md:143`) — strongest same-token point, worst license friction.
- FF: the unverified local ×1.52 dedup+filter claim (`FEWER-TOKENS-BETTER.md:31-37`,
  −0.161 BPB asserted, no primary artifact) stays **dead for dedup** per
  `DEDUP-AB.md`; §4 re-tests the *filter half only*, on a raw pool, which is
  the part the dedup A/B could not see (its arms differed in 0.83% of tokens).

## 2. Our filter (production pick, pre-registered)

Buy the filter, don't build it: **FineWeb-Edu stream, educational_score ≥3**
(precomputed column, ODC-By + CC Terms per `BEST-DATA.md:141`), mixed per
`BEST-DATA.md:148-152` (≈70/30 FineWeb-Edu/DCLM-baseline by mass inside the
new web stream) for the production build. Classifier build cost avoided:
0 H100-h (paper spent 6,000 H100-h over 15T; per-token that is ~0.4 H100-h
per 1B tokens ESTIMATE — trivial at our pool size even if we had to re-score,
but re-scoring is unnecessary while the column ships with the dataset).

If a self-built filter is ever needed (e.g. on RPJ-V2 pools), the DCLM recipe
is the cheap one: fastText on ~400k balanced docs (CPU-minutes to train),
top-10% keep; CCNet head-bucket + Gopher heuristics as pre-filter. The
FineWeb-Edu embedding classifier is the expensive variant and is not worth
rebuilding at 191M scale.

## 3. Expected BPB delta — ESTIMATE (method shown, not measured)

Two independent conversions, both labelled ESTIMATE:

1. **Scaling conversion.** If filtering = ×1.3 effective tokens (the
   pre-registered pass bar already in `EFFICIENCY-BUDGET.md:211-216`), then
   ΔBPB ≈ −slope × ln(1.3). Local slope at 4000 steps (32.8M tokens) is
   between the late-ladder slope (−0.021 BPB/ln D, from 0.9527@1.2B →
   0.9432@1.9B, `SCALING-LADDER.md:18`) and the early-training slope
   (~−0.49 BPB/ln D over steps 200–800 in `DEDUP-AB.md:70-73`, warmup-inflated).
   Taking slope 0.08–0.23/ln D at 32.8M tokens: **×1.3 ⇒ −0.021 to −0.060 BPB;
   ×1.5 ⇒ −0.032 to −0.093 BPB. ESTIMATE.**
2. **Downstream conversion (sanity bound).** FineWeb-Edu's +12% relative MMLU
   and +24% relative ARC at 350B tokens (1.71B) has no published BPB twin, so
   no honest direct conversion exists. It bounds expectations the other way:
   if downstream gains of that size carried *zero* BPB_edu gain, our BPB gate
   would be measuring the wrong axis — hence the dual-heldout design and the
   §5 follow-on note.

Central ESTIMATE for the thesis: **−0.04 BPB_edu at 32.8M tokens, ×1.4
effective tokens — ESTIMATE.** Broad-heldout ΔBPB: −0.01 to +0.03 ESTIMATE
(distribution narrowing per FineWeb §4.2; could be slightly positive/worse).

## 4. Decisive A/B spec (fixed tokens, BPB gate)

### 4.1 Pool and arms

- Pool: raw unfiltered English CC slice, **not hard15**. Primary source:
  FineWeb `sample-10BT`-class shards (pre-edu-filter, with
  `educational_score` column) or RPJ-V2 `head_middle` en snapshots
  2023-06 + 2022-49 (card's own example pairing). Raw pool ≥378M tokens so
  the ≥3/top-10% slice alone fills 32.8M unique tokens (8.7% keep rate:
  32.768M / 0.087 ≈ 378M ESTIMATE arithmetic). Seeded doc-hash subsample,
  never head slices (`BEST-DATA.md:283-284` precedent).
- **Arm A (control):** random sample from pool, language/length base filters
  only. **Arm B (filter):** same pool, educational_score ≥3 docs only
  (fallback if scores unavailable: DCLM fastText top-10%, §1.2 recipe).
  Exploratory Arm C (only if budget remains, never gates): RPJ-V2 signals —
  CCNet head bucket + Gopher rules + `ml_wikiref` top decile.
- Dedup held constant: exact-hash doc dedup for heldout disjointness only;
  **no MinHash pass in either arm** — dedup is measured ×1.0
  (`DEDUP-AB.md:110-114`) and including it would confound the filter effect
  with a known null. Keep-rate and pool multiplier recorded in manifest.

### 4.2 Training (identical both arms, paired)

| knob | value |
|---|---|
| model/config | 191M `configs/train138m.toml` shape as in `DEDUP-AB.md:53-58` (12L, d768, seq 2048, ternary body, nvfp4, lr 1e-5 WSD), frozen tokenizer both arms |
| steps × tokens | **4000 steps × 8192 tok/step = 32,768,000 tokens/arm** (800-step screening explicitly *not* decisive: single-seed swings ±0.32 BPB in `DEDUP-AB.md:99-104`) |
| seeds | **3 paired seeds (7, 8, 9)**: same init + same window starts per seed pair (`TokenBin` RNG pairing, `DEDUP-AB.md:60-62`); only data content differs |
| runs / wall | 2 arms × 3 seeds × 4000 steps; at solo median 15,183 tok/s (`DEDUP-AB.md:79-80`) = 2,158 s/run ≈ 36 min → **≈3.6 GPU-h total** (2.2 GPU-h at 25,344 tok/s ladder rate) |
| GPU discipline | solo GPU, sequential arms, no sharing (the `DEDUP-AB.md:81-84` confound is banned by spec) |
| eval | every 500 steps; `eval_batches=32` (65,568 tok/eval as in dedup A/B) minimum, 64 preferred; primary metric = median of last 3 evals |

### 4.3 Heldouts and gates (pre-registered)

Draw both heldouts from the same raw pool, doc-hash + MinHash disjoint from
*both* arms, bytes/token recomputed per slice (never cross-stream
denominators, `BEST-DATA.md:307-310`; denominator discipline per
`SCALING-LADDER.md:23-26`):

- **EDU heldout (primary):** educational_score ≥3 docs, ~2M tokens.
- **BROAD heldout (guardrail):** random pool docs, ~2M tokens.

| verdict | gate (all on paired-seed medians) |
|---|---|
| **PASS — bank filter** | ΔBPB_edu (B−A) ≤ −0.020 in ≥2 of 3 seeds **and** paired mean ≤ −0.020 **and** ΔBPB_broad ≤ +0.030 (guardrail) |
| **FAIL — row #2 → ×1.0** | paired mean ΔBPB_edu > −0.005, **or** ΔBPB_broad > +0.030 with edu gain < 0.020 (pure narrowing, no knowledge gain: reject for general pretrain; may still use as anneal slice) |
| **INCONCLUSIVE — one extension** | otherwise: extend the single best seed pair (the one with median \|Δ\|) to 8000 steps once, re-apply same gates on that pair; no second extension, no seed shopping |

Also recorded, not gated: tokens-to-equal-BPB if curves cross cleanly enough
to interpolate (dedup A/B could not, `DEDUP-AB.md:102-104`); train-loss blocks;
keep-rate / pool multiplier.

### 4.4 What this A/B cannot prove

BPB_edu is a proxy. The primaries' gains are downstream (MMLU/ARC/Core) at
1B–7B and 28B–350B tokens; at 191M/32.8M tokens downstream is near-random and
uninformative, so BPB is the only resolvable axis here. A PASS licenses
"filter wins on knowledge-domain BPB at decisive-screening scale", not
"MMLU parity" — the Chinchilla-scale build (`BEST-DATA.md` §4 mix) is the
follow-on confirmation, with the same dual-heldout BPB reported through it.

## 5. Spec sheet — decision consequences

| outcome | banked data multiplier (row #2) | plausible product (`EFFICIENCY-BUDGET.md` §3) | production action |
|---|---|---|---|
| PASS (ESTIMATE expected) | ×1.30 (conservative end of ESTIMATE range; ×1.52 claim stays dead) | central ×2.24 stands | BEST-DATA mix as written: FW-Edu ≥3 stream + DCLM complement; re-measure 64k fertility on filtered mix before tokenizing the build (vocab↔data overlap, `EFFICIENCY-BUDGET.md:71-72`) |
| FAIL | ×1.0 | central ×2.24 → **×1.87** (raw product 3.17/1.30 = 2.44, ^0.7 haircut = 1.87; ESTIMATE arithmetic on published point estimates) | spend the web budget on unfiltered-but-base-filtered pool + scale; revisit filter only as late anneal slice |
| INCONCLUSIVE after extension | ×1.0 banked, ×1.15 noted as unbanked upside | central → ~×2.0 (ESTIMATE) | no filter-specific build cost; use FW-Edu stream anyway if access is free (it costs nothing to prefer kept docs when pool is abundant) |

Overlap warning carried from the ledger: vocab corpus-match gain (−6.66% of
the −11.25% fertility, `TOKENIZER-FINALMIX.md:59-60` via
`EFFICIENCY-BUDGET.md:72`) partly *is* the filtered-mix effect. If Arm B
passes, do not multiply vocab-headline ×1.127 by data ×1.30 naively — use
pure-vocab ×1.052 in the product, exactly as `EFFICIENCY-BUDGET.md:142` does.

Cheapest next step (≤0.3 GPU-h, no training): prove pool access + score
column on one shard (FineWeb sample shard edu-score histogram, or RPJ-V2
2023-06 en head_middle signal file), compute the true keep-rate and pool
multiplier on ≥378M raw tokens, and only then launch §4.2. If keep-rate
comes out <3%, the pool is too small for a clean fixed-token test and the
spec falls back to top-20% by score with the threshold change recorded
*before* any run — not after seeing BPB.

## Sources

- Penedo et al., FineWeb/FineWeb-Edu: https://arxiv.org/abs/2406.17557 (classifier §4, ablations §3.1/3.4–3.7, Paloma §4.2)
- Li et al., DCLM: https://arxiv.org/abs/2406.11794 (filtering Table 4/5, scaled abstract results)
- Weber et al., RedPajama-V2: https://arxiv.org/abs/2411.12372 ; card https://huggingface.co/datasets/togethercomputer/RedPajama-Data-V2 (signals table, Gopher example; no ablation)
- Repo: `train/research/EFFICIENCY-BUDGET.md` row #2 + §6.2; `BEST-DATA.md` §3.1–3.2, §5; `DEDUP-AB.md`; `NEXT-MODEL-DATA.md:122-128,250,389`; `SCALING-LADDER.md:14-18,23-26`; `FEWER-TOKENS-BETTER.md:31-37` (dead ×1.52 claim)

## 6. R21 probe (measured, 2026-12-13): pool + scorer + pairing, one shard

Tool: `tools/data_quality_probe.py` (no downloads, no training, CPU only).
Full JSON: run with `--out` (numbers below are that run's output).

**Pool found.** `/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e/dormouse-datasets/dclm/global-shard_01_of_10/local-shard_0_of_10/`:
279 `*_processed.jsonl.zst` shards = 72,188,908,509 B compressed (only global
shard 01/10 downloaded). Scanned shard measured: 61,000 docs, 322,471,869 text
bytes, 30,000 docs encoded = 39,355,215 trainer tokens (mean 1,311.8 tok/doc,
`tokenizer32k.json`). Pool size ESTIMATE (single-shard rates x compressed-byte
scale): **40.9B tokens** (per-shard-count floor 22.3B) vs §4.1 spec minimum
378M — exceeded ~100x. Excluded, inventoried not used: fw2_rus parquet
48,396,373,004 B (Russian, not the English pool), `data-bytes-final` hard15
rows 10,148,988,322 B (already upstream-filtered, §0). Pool caveat: processed
(extraction + language + BFF counts upstream, common to both arms), quality-
unfiltered (score median 0.064, below).

**Scorer.** Primary (§1.1/§2/§4.1, educational_score >= 3 or the
Snowflake-arctic-embed linear classifier): **BLOCKED-WEIGHTS**. No arctic/
snowflake/fineweb-edu-classifier weights in `~/.cache/huggingface` or
`/mnt/.../hf-home`; `HuggingFaceFW/fineweb-edu` caches hold only a 26,354 B
README blob in both homes. Missing artifacts: (1) arctic-embed
`model.safetensors`, (2) FineWeb-Edu linear head weights, (3) FineWeb shards
carrying the `educational_score` column. Fallback used openly instead (§4.1
fallback + §1.2): the shard's precomputed column
`fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train_prob`, scored on
all 61,000 docs in 4.24 s: mean 0.1707, p10 0.0223, p25 0.0316, p50 0.0645,
p75 0.1887, p90 0.5249, p99 0.9837. Top-decile (doc rank >= p90) holds only
**5.59% of tokens** (top docs are shorter), so one 32.768M filtered arm needs
a **586M-token** pool, not 378M (keep-rate >= 3%, so top-10% stands per §5).

**Pairing sanity (seed 7, same shard, exact trainer tokens).** Target
1,000,000/arm: filtered 1,338 docs = 1,000,439 tok; random 766 docs =
1,004,182 tok; disjoint by construction, dedup off. Throughput: scan 14,376
docs/s (33.3 MB/s compressed), encode 1.24M tok/s; scanning the 586M-token
pool needed for one arm ≈ 31 s. GPU snapshot at probe run: GPU0 3,247 MiB
(anything else's load appeared mid-probe; excluded by the <2 GiB rule), GPU1
681 MiB — no GPU was used (fallback column is CPU).

**Verdict: CONDITIONAL GO.** The §4 A/B is runnable today **as the §4.1
fallback** (DCLM fastText top-decile vs random, same local pool, dedup off):
data build is minutes of CPU; training stays 6 runs x 2,158 s = **3.60 GPU-h**
at 15,183 tok/s (§4.2). **NO-GO for the primary edu>=3 arm** until a download
step lands FineWeb shards with `educational_score` or the classifier weights
above (dataset id per `BEST-DATA.md:141`: `HuggingFaceFW/fineweb-edu`; resolve
the sample file list from the card at download time — not done here, per task).

Exact launch commands (fallback A/B; configs from `configs/dedup_raw.toml`
with only `data.train`/`train.out`/seed changed, per `DEDUP-AB.md:53-58`):

```
.venv/bin/python tools/data_quality_probe.py --arm-tokens 32768000 \
  --emit-arms <arm-dir>   # extend per-shard runs over ~8 shards, concat .bytes, encode to .bin
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m dormouse_train.cli train \
  --config configs/r21_random.toml  --steps 4000   # seeds 7,8,9, solo, sequential
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m dormouse_train.cli train \
  --config configs/r21_filtered.toml --steps 4000  # stop and re-pin GPU if others >= 2 GiB
```

Heldouts (§4.3, EDU+BROAD ~2M tok each, hash/Minhash-disjoint from both arms)
draw from the same pool with the same pairing code before any run; record the
5.59% keep-rate / 586M pool in the manifest before launch, not after BPB.

## arms build (R21 FALLBACK, built 2026-12-13, CPU only, no training launched)

Tool: `tools/data_quality_probe.py --build-arms` (load gate loadavg1 < 50 at
start: 34.81; threads <= 4 via `RAYON_NUM_THREADS=4 OMP_NUM_THREADS=4
MKL_NUM_THREADS=4`; disk guard >= 3 GiB free on target before write: 373.8 GB
free at start, 373.7 GB at end on `/mnt/e43497ab-.../dormouse-datasets/`).
Log header estimate before run: 586M-token pool ~= 447k docs ~= 31 s scan +
~130 s encode at probe rates, realistic 5-15 min, hard cap 2700 s (45 min),
no partial arms on cap. **Actual wall: 647.6 s.** Scanned 8 shards
(`shard_00000000`..`shard_00000007_processed.jsonl.zst`), 698,405 scored docs,
stopping at the first shard boundary where all candidate estimates cleared
their buffers (filtered est. 39.9M tok, random-lottery 74.3M, heldout 9.7M).
A tiny-target smoke build (200k/50k tokens, 19.4 s) preceded the full run and
passed `check_manifest` on all three bins; smoke dir left in
`/tmp/opencode/r21-smoke` (not a deliverable).

**Threshold (choice stated).** Doc-level p90 of the precomputed column
`fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train_prob` over all
61,000 scored docs in shard 0, probe `pct()` exact: **0.5249453783035278**
(§6 printed 0.5249). Doc-rank rule follows the probe (not token-rank).
Pool-wide result of that fixed shard-0 threshold over the 698,405 scanned
docs: doc share **8.323%**; token share **4.283%** (ESTIMATE from the
unbiased random-lottery candidate sample, 55,645 docs encoded; §6 single-shard
measured 5.59%). Arm B is therefore "score >= shard-0 p90", an 8.3%-of-docs
slice pool-wide, not an exact pool top-decile. Dedup **off** both arms (no
MinHash, no exact dedup pass; doc_hash used only for disjointness accounting,
probe code). Packing: `tokenizer32k.json` `encode_batch(add_special_tokens=False)`
(probe exact), **no EOS token inserted** (`build_token_mix.py` default
`eos_token=None`; `eos.py` known id-4 defect: this tokenizer's id 4 is `"`,
no honest EOS gate exists), docs concatenated in seeded shuffled picked
order, last doc truncated to hit the exact token target.

| arm | docs | tokens in bin | before trunc. | sha256 (bin bytes) |
|---|---|---|---|---|
| FILTERED (`filtered/train.bin`) | 47,989 | 32,768,000 | 32,769,178 (trunc. 1,178) | `c68ad09e7d1c63272c86a4128ad5f8d0c2960da0e3728952d84802755f68d483` |
| RANDOM (`random/train.bin`) | 24,331 | 32,768,000 | 32,820,411 (trunc. 52,411) | `77ce67e7bb96fd902d4d8d520eee6bd19a4174a444c57676a498d2c10a249a4f` |
| heldout NEW (`heldout/heldout.bin`) | 725 | 1,000,000 | 1,001,344 (trunc. 1,344) | `a819172a752e1c1d2025b9a85067939b92365fa73609e35f1a16d61b70a4c99f` |

Bins are uint16, 65,536,000 B per arm (~131 MB total with heldout).
**Disjoint assert:** doc_hash sets of the three picked sets pairwise
disjoint (asserted in code before any bin was written, recorded
`disjoint_doc_hash_assert: true` in the manifest). Random neighbours:
random candidates drawn by seeded hash lottery (p=0.08, seed 7) over the
same scanned pool, filtered picks removed before the random take; heldout
candidates by separate lottery (p=0.01, seed 7), both arm picks removed,
shuffle seed 7001. Seeds: arms/lottery **7**, heldout shuffle **7001**.

**Heldout: NEW broad guardrail, 1M tokens.** No existing heldout for this
pool is named in §6; the hard15 `heldout.bin` used by `dedup_raw.toml` is a
different, already-filtered pool and was not used. This bin is the §4.3
BROAD guardrail only. The §4.3 EDU primary heldout (~2M tok, score >=
threshold, disjoint) is **not built** by this fallback task: before a PASS
is read on the §4.3 gate, the manager must draw it (same pairing code,
disjoint from both arms) or re-scope the gate to broad-only explicitly.

Output root (chosen over `train/data-quality-ab/` because `/mnt/.../
dormouse-datasets/` probed writable, 349 GiB avail):
`/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e/dormouse-datasets/data-quality-ab-r21/`
with `manifest.json` (top), per-arm `train.bin`/`heldout.bin` plus
`<bin>.json` sidecars (tokens/documents/dtype=`uint16`, sources share 1.0,
full `tokenizer_sha`, `bytes_per_token` measured per stream). Verified
after build: `sha256sum` of all three bins equals the manifest hashes, and
`check_manifest` (with tokenizer) returns ok for all three
(32,768,000 / 32,768,000 / 1,000,000 tokens, no violations). Sidecar
documents counts mean `doctor`'s EOS check will still flag these bins per
the `eos.py` known defect (no separator token exists to count), same as
every `eos_token=None` corpus; that flag is inherited, not new breakage.

**Training commands (ready, NOT launched).** Per §6: create
`configs/r21_{filtered,random}_s{7,8,9}.toml` from `configs/dedup_raw.toml`
with only `data.train` = the built arm bin above, `data.heldout` = the NEW
heldout bin above, `train.seed` = 7/8/9, `train.out` = per-run dir changed
(no CLI seed override exists in `cli.py`). Then, solo sequential, re-pin GPU
if other processes hold >= 2 GiB there (rule in §6):

```
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m dormouse_train.cli train --config configs/r21_filtered_s7.toml --steps 4000
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m dormouse_train.cli train --config configs/r21_filtered_s8.toml --steps 4000
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m dormouse_train.cli train --config configs/r21_filtered_s9.toml --steps 4000
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m dormouse_train.cli train --config configs/r21_random_s7.toml --steps 4000
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m dormouse_train.cli train --config configs/r21_random_s8.toml --steps 4000
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m dormouse_train.cli train --config configs/r21_random_s9.toml --steps 4000
```

4000 steps x batch 1 x seq 2048 x pack_docs 4 = 32,768,000 tok/run, sized to
the bins above. Training not launched by this build.

## AB training results (R21 FALLBACK, 2026-12-13, measured)

Correction applied: seeds **7/8/9** (not 0/1/2), bins exactly as built above
(sha256 re-verified before training: filtered `c68ad09e…32755f68d483`,
random `77ce67e7…c10a249a4f`, heldout `a819172a…43609e35f1a16d61b70a4c99f` —
all match the manifest; sizes 65,536,000 B/arm, heldout 2,000,000 B).
Configs `configs/r21_{filtered,random}_s{7,8,9}.toml` derived from
`configs/dedup_raw.toml` changing only `data.train`/`data.heldout`/`seed`/`out`
(plus `ckpt_every` 2000→4000 for the ≤1-ckpt/run disk rule; final ckpt is saved
at `done==total` regardless). Environment fix, not a hyperparameter change:
`PYTHONSAFEPATH=1 PYTHONPATH=$PWD/src` (cwd `train/kernels/` shadowed the HF
`kernels` package and broke the FLA import; attempt 1 died in 51 s). Threads
≤4 (`OMP/MKL/RAYON=4`). Device: all six runs pinned GPU1 after verifying
<2 GiB others at launch in the same call (polls in `runs/data-quality-ab/`).
Effective config echoed per run in `runs/data-quality-ab/<run>.log` (191M:
12L d768, lr 1e-5 WSD, pack 4×2048=8192 tok/step, `cuda_graph=true`); journal
start records carry per-run `config_sha` and corpus digest (filtered
`47f408b9…`, random `8a41a67a…`, 65,536,000 B each) — benchmark config received.

Metric (stated exactly): journal live-weight `bpb`, median of last 3 evals
(steps 3599/3799/3999, `eval_every=200`), `eval_batches=32` deterministic
2048-token windows from the heldout start = 65,568 tok/eval (same protocol as
`DEDUP-AB.md:53-58`), denominator = heldout sidecar `bytes_per_token=4.155571`
(heldout.bin.json; config fallback 3.63578 unused). Heldout N: **725 docs /
1,000,000 tok** broad NEW guardrail only. The §4.3 EDU primary heldout was
**not built** (see arms-build note above): ΔBPB_edu is **not evaluable** from
this run; no edu-proxy number is reported or invented.

| run | wall s | BPB_broad (median last3) |
|---|---:|---:|
| filtered_s7 | 2706 | 2.137391 |
| random_s7 | 2566 | 2.121165 |
| filtered_s8 | 2381 | 2.127851 |
| random_s8 | 2384 | 2.091040 |
| filtered_s9 | 2356 | 2.121599 |
| random_s9 | 2384 | 2.105006 |

ΔBPB_broad (filtered−random) per paired seed: s7 **+0.016226**, s8 **+0.036811**,
s9 **+0.016593**; paired mean **+0.023210**, median +0.016593. Filtering is
worse on the broad heldout in all 3 seeds (distribution narrowing, §1.1) but
the paired mean stays inside the +0.030 guardrail. Total pinned wall
14,777 s (4.10 GPU-h; 15,231 s incl. polls/gaps, inside the 5 h cap);
6 final ckpts only (1.1 GB each, `runs/data-quality-ab/`, 6.5 GB total).

**Gate verdict: NOT PASS.** The §4.3 PASS gate needs ΔBPB_edu ≤−0.020 in ≥2/3
seeds and paired-mean ≤−0.020 — the edu heldout does not exist, so PASS cannot
be read (this is unmeasured, not a measured edu FAIL). Read broad-only, the
evidence is a small broad worsening within guardrail. Do not bank row #2 ×1.30
on this result: under a FAIL/broad-only re-scope the multiplier falls to ×1.0
and the plausible product ×2.24 → **×1.87** (§5). Deciding run: build the
disjoint edu heldout (hashes saved this time) and eval the saved final ckpts
on it post-hoc, or re-scope the gate explicitly before any PASS claim.

## edu posthoc (R21 FALLBACK, 2026-12-13, measured)

Tool: `tools/data_quality_probe.py --edu-heldout-build / --edu-eval` (this
extension; CPU build, GPU1 eval pinned at 30–213 MiB used, cap 2400 s not hit).

**Edu-proxy heldout built.** `…/data-quality-ab-r21/edu-heldout/heldout.bin`:
fastText docs with score ≥ 0.5249453783035278 (shard-0 p90, doc-level), target
1,000,000 tok. Disjointness construction: candidates only from pool shards
after the arms-build `scanned_shards` (shard_00000008 onward); every doc_hash
in shards 0–7 (698,043 unique of 698,405 docs) banned, picked-set disjointness
asserted in code. Picked 1,375 docs (candidates 1,870, all from
shard_00000008), exact 1,000,000 tokens, sha256
`adc6b7b0006dc7891d0dce569c5fe893ea549e37083a77f819a388def77a6023`,
`bytes_per_token=3.894984` (whole-file, ≤8M rule as arms build), sidecar +
`edu-heldout-manifest.json` alongside. N per eval: 32×2048-tok windows =
65,568 tok, same subset method as training evals (`cli._evaluate` path:
`heldout_loss` batches=32/batch=1/seq=2048, sidecar-bpt denominator).

**Per-ckpt BPB_edu** (final ckpts, GPU1; rerun bit-identical, 117 s/pass):

| ckpt | BPB_edu | loss |
|---|---:|---:|
| filtered_s7 | 2.136361 | 5.767741 |
| random_s7 | 2.775859 | 7.494257 |
| filtered_s8 | 2.213263 | 5.975362 |
| random_s8 | 2.195915 | 5.928526 |
| filtered_s9 | 2.141880 | 5.782640 |
| random_s9 | 2.193435 | 5.921829 |

**Integrity check (load-bearing):** post-hoc broad BPB from the same ckpts vs
journal final eval: the five other ckpts reproduce within +0.008…+0.024, but
**random_s7/ckpt.pt does not** (post-hoc broad 2.485838 vs journal 2.100891,
+0.385). Its edu number measures a broken checkpoint, reproduced exactly
twice: **pair s7 is excluded from the gate** (filtered_s7's own ckpt verifies
fine; it simply has no valid pair).

Valid-pair ΔBPB_edu (filtered−random): s8 **+0.017348** (filtered worse),
s9 **−0.051555** (filtered better); paired mean **−0.017104**.

**Verdict: FAIL.** Gate needs Δ≤−0.020 in ≥2/3 seeds and paired mean ≤−0.020:
1 of 2 valid pairs passes and the valid-pair mean (−0.0171) misses −0.020.
(Naively including the broken s7 ckpt would read PASS at mean −0.2246 — that
reading is an artifact of the corrupted checkpoint and must not be banked.)
Broad guardrail from training journals: paired mean +0.023210 ≤ +0.030.
Consequence per §5: row #2 multiplier → **×1.0**, plausible product
×2.24 → **×1.87**. Remedy if wanted: retrain random_s7 (or re-save its ckpt)
and re-eval; s8/s9 numbers stand either way.

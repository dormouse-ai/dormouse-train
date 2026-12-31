# Data foundry: own dedup, quality, verified subsets, mixes, manifest

Date: 2026-12-22. CPU only, GPU untouched, no git commit, no large artifacts written.
Tool: `train/tools/data_foundry.py` (pipeline version `data-foundry-0.1`), test:
`train/tests/test_data_foundry.py`. Self-test: 35 checks pass in 0.08 s, ruff clean.

This is the reference design plus working code for building our own corpora from public
data. It complements, not replaces, the existing `minhash.py`, `decontaminate_heldout.py`
and the C++ SA-IS in `wt-v3/tools/exponent_cpu_gates.cpp`.

## 1. Dedup

### 1.1 Exact hash
- Key: sha256 of whitespace-collapsed lowercase text (`normalize_text`, `exact_hash`).
- Identical normalized digest is a duplicate. 32-byte digest, no fuzzy tolerance.
- Measured on 4 KB docs: 0.116 ms/doc, 35.4 MB/s single core (regex normalization bound).
  1B tokens (~4 GB text, ~1M docs) = ~2 min and ~0.1 GB set; 10B tokens (~10M docs) = ~19 min
  and ~1 GB. Shard by source; store binary digests, not hex strings.

### 1.2 Eval-contract overlap: 64-byte shingles
- Normalize text, take every 64-byte window, hash with blake2b-64 (`shingle_hashes`).
- `EvalShingleIndex` built from the frozen contract; any shared shingle (`EVAL_MIN_SHARED=1`)
  drops the document. This is the decontamination gate, stronger than token 13-gram for
  raw-text streams; keep `decontaminate_heldout.py` 13-gram for token bins.
- Real data: `data-bytes-v3/eval-contract-heldout.bytes` (601,884 B) yields 599,127 unique
  shingles (index ~40-50 MB RAM). 4 MB slice of `train.bytes` (4,194,241 windows) had 0
  matching windows; `agentic-special-heldout.bytes` (670,215 windows) had 0. The 4 MB sample
  is not the full 1.2 GB train stream; rerun the full scan at build freeze.
- Speed: 1.5 MB/s single core (1.48M windows/s). 1B tokens (~4 GB) = ~44 min; 10B (~40 GB)
  = ~7.4 h single core, ~22 min at 20 cores. Parallelize by shard, share the eval set.

### 1.3 Near-dup: MinHash LSH and SimHash
- MinHash over 9-byte shingles (same width as existing `minhash.py`; 64-byte windows cover
  too much of a short chat/agent document for a stable Jaccard). 64 permutations, fixed
  salts (seed 2026), bands=8 x rows=8: S(J) = 1 - (1 - J^8)^8, inflection near J=0.8.
  Drop on any band match (`MinHashLSH.add` returns False). Self-test: edited copy est.
  J=0.84 dropped, unrelated kept.
- SimHash: 64-bit majority vote over 9-byte shingle hashes, drop when Hamming <= 3
  (`simhash_near_dup`). 8 B/doc, no LSH buckets; use as cross-check or cheap second opinion.
  Self-test: near copy distance 3, unrelated distance 30.
- Memory: MinHash index ~1 KB/doc (8 band keys in a Python dict) = ~1 GB / 1M docs,
  ~10 GB / 10M docs; shard by source/band or use a flat C++ index at 10B scale.
  Speed measured: 2.05 ms per 4 KB doc (2.0 MB/s), 1M docs = ~34 min single core,
  10M docs = ~5.7 h single core (~17 min at 20 cores). SimHash 2.22 ms per 4 KB doc.
- Thresholds: exact digest; eval shared >= 1 of 64 B; MinHash 8x8 at J~0.8; SimHash <= 3
  bits; substring >= 64 B. Each is a named constant in the module and in the manifest.

### 1.4 Substring dedup: SA-IS + LCP
- Python SA-IS (ACL-style) + Kasai LCP. Documents are concatenated with separator 0,
  bytes mapped to 1..256; LCP is capped by remaining doc length; pairs with shared span
  >= 64 B are union-found and the earliest doc id survives (`substring_duplicates`,
  `dedup_documents`). Self-test: SA matches naive suffix sort on 35 random sequences;
  planted 170-byte span found; no false pair.
- Python speed: ~700 KB/s (100 KB = 0.14 s), fine for shards/reference. For 1-10B tokens
  use the existing C++ SA-IS (`wt-v3/tools/exponent_cpu_gates.cpp`): measured 319.8M
  tokens in 181 s, peak ~5.5 GB. Linear estimate: 1B tokens ~9.4 min, ~17 GB; 10B tokens
  ~1.6 h, ~170 GB, so shard at 0.5-1B tokens (~8-17 GB) on this host (125 GB RAM, ~43 GB
  available at measurement), or use fixed-length rolling-hash sort (8 B/position, ECRD
  pattern) when only fixed 64 B copies are needed.

### 1.5 Cross-dataset dedup and counters
- `dedup_documents` order: empty -> exact -> eval overlap -> MinHash LSH -> SimHash
  (optional) -> substring SA-IS. `seed_docs` pre-seed exact/MinHash/SimHash/substring
  (cross-source and heldout); `eval_docs` or a prebuilt `EvalShingleIndex` drop
  contaminated docs. Keep the earliest doc, record `drop_reasons` per doc id.
- Stats written to manifest: submitted, kept, keep_rate, empty/exact/eval/near/substring
  drops, substring_pairs, max_shared_substring, eval_shingles, thresholds; invariant
  kept + all drops = submitted.
- Run per source, then cross-source against owned rows and heldout. Upstream dedup
  (FineWeb/DCLM/Stack) cannot see cross-source duplicates. On already deduped hard15 the
  measured near-dup mass was 0.8% and pool multiplier x1.008 (`DEDUP-AB.md`); bank x1.0
  until a paired BPB A/B proves more. The raw BEST-DATA build must measure its own
  multiplier before any credit.

## 2. Quality and verified subsets

### 2.1 Heuristic filter
`quality_metrics` + `quality_filter` with three profiles (thresholds in code):

| profile | min chars | alpha>= | stopwords>= | unique words>= | repeat 5-gram<= | line repeat<= | max char run<= |
|---|---:|---:|---:|---:|---:|---:|---:|
| prose | 200 | 0.55 | 0.05 | 0.25 | 0.30 | 0.50 | 40 |
| code | 100 | 0.15 | 0.00 | 0.15 | 0.60 | 0.70 | 80 |
| chat | 80 | 0.45 | 0.04 | 0.20 | 0.40 | 0.60 | 50 |

All profiles cap 200,000 chars. Metrics: alpha ratio, stopword ratio, unique word ratio,
repeated word 5-grams, repeated lines, max char run. Measured 0.61 ms per 4 KB doc
(6.7 MB/s): 1B tokens ~10 min single core; 10B ~100 min single core, ~5 min at 20 cores.
Self-test rejects short, repetitive, symbol-only docs and keeps prose.

### 2.2 Optional classifier
- `HashedLinearClassifier`: hashed word uni/bi-grams, 2^14 buckets, logistic SGD, CPU,
  no downloads. `quality_filter(..., classifier=clf.score, classifier_threshold=0.5)`.
  Self-test: good 0.987 vs bad 0.000; hook keeps the good doc.
- For production, plug a precomputed score (FineWeb-Edu educational_score, DCLM fastText
  probability) through the same callable; do not silently substitute a heuristic.

### 2.3 Verified subsets with provenance
- `verify_code`: writes code+tests, runs `python -I -c` in a tempdir with timeout (10 s);
  pass = exit 0. Checker name `python-subprocess+assert`.
- `verify_math`: extracts last `\boxed{...}` or last line (strips `answer:`); exact
  canonical match plus exact rational equality via `Fraction` (0.75 == 3/4). No tolerance.
- `verify_agentic`: calls the task checker on the trajectory; accepts bool or
  (bool, detail); checker exception = failed record.
- Every `VerifiedRecord` carries kind, task_id, passed, checker, detail, input_sha256,
  provenance (source, url, license, split, pipeline_version). `verified_manifest` excludes
  failed records, counts passed by kind, and hashes canonical passed records into
  `content_sha256`; licenses are collected for the manifest.
- Self-test: 7 records (code 2, math 3, agentic 2) -> 4 passed (1/2/1), content hash set.
- Safety: `verify_code` executes code. Tempdir + timeout + `-I` is a guard, not a sandbox;
  run public/untrusted code under a container or unprivileged user at scale.

## 3. Mix recipes and cheap comparison

Three recipes in `MIX_RECIPES` (shares of seen tokens; epoch caps web/code 2, chat/agent 4):

| recipe | web | code | chat | agent | focus |
|---|---:|---:|---:|---:|---|
| balanced | 0.72 | 0.18 | 0.06 | 0.04 | BEST-DATA/NEXT primary |
| code_math | 0.55 | 0.30 | 0.09 | 0.06 | code + math/reasoning |
| agentic | 0.62 | 0.14 | 0.14 | 0.10 | instruction/agent, supply-gated |

Every recipe requires: quality profile per component, exact + MinHash + substring dedup,
64-byte eval shingle overlap + 13-token n-gram decontamination, verified-only agent data
(checker_passed, per-family minima), seeded subsample by doc hash, and overflow to web
when a component's unique pool x epoch cap is short. No silent repetition (cont_v1
56-pass corner). `allocate_mix` implements target = budget x share, cap = pool x epoch_cap,
shortfall to web up to its cap; self-test balanced 1000 tokens with pools web 10k, code
100, chat 10, agent 2 -> web 772, code 180, chat 40, agent 8 (chat/agent capped).

Cheap comparison (`comparison_protocol`): 50M tokens per arm, 191M model, same config,
seq 2048, batch 8192, 6103 steps (49,995,776 tokens), seeds (7, 8) paired on identical
window starts, primary metric BPB on `data-eval-contract/heldout.bin` (64 x 2048 =
131,072 scored tokens, denominator `bytes_per_token_scored`). Decision rule: paired delta
>= 0.01 BPB, same sign on both seeds, report per-component heldout and dedup/quality
stats, bank no dedup credit. Cost at 24k tok/s: 0.58 h/arm; 3 arms x 2 seeds = 3.47 GPU-h
(estimate, not run; GPU was busy).

## 4. Manifest schema

`build_manifest` / `validate_manifest` / CLI `manifest-check`. Schema
`data-foundry-manifest-v1`, `pipeline_version`, `name`, `created_at`, `split`
(train|heldout|eval-contract|valid), `kind`, `sources`, `tokenizer`, `counts`, `dedup`,
`quality`, optional `recipe`, `verified`, `notes`.

Required per source: name, url, revision, license, sha256 (64 lowercase hex), docs,
tokens, bytes, optional share summing to 1. Required tokenizer: name, sha256, vocab.
Counts: docs, tokens, bytes, bytes_per_token, which must equal bytes/tokens within 0.1%.
Dedup: submitted, kept, empty/exact/eval/near/substring drops, thresholds
(shingle_bytes=64, minhash_bands/rows, substring_min_bytes); kept + drops = submitted.
Quality: profile, kept, dropped, optional classifier. Recipe: shares sum to 1,
decontaminate object. Verified: records, passed <= records, by_kind, content_sha256.

Validator rejects missing fields, bad hashes, unverified/unknown licenses, inconsistent
counts, bad dedup sums, shingle_bytes != 64, recipe shares != 1, and verified passed >
records. Self-test builds one valid manifest and four tampered copies (license, sha,
dedup sum, bytes_per_token, recipe shares), all rejected.

## 5. Commands and measured evidence

```
cd /home/sehaxe/dormouse2/train
.venv/bin/python tools/data_foundry.py selftest
.venv/bin/python tools/data_foundry.py eval-overlap \
  --train data-bytes-v3/train.bytes --eval data-bytes-v3/eval-contract-heldout.bytes \
  --limit-mb 4
.venv/bin/ruff check tools/data_foundry.py && .venv/bin/ruff format --check tools/data_foundry.py
.venv/bin/pytest tests/test_data_foundry.py -q
```

Measured this session: selftest 35/35 checks in 0.08 s; ruff check and format pass;
eval-overlap 4,194,241 windows, 0 hits, 2.96 s; stage benchmarks 35.4 MB/s exact,
2.05 ms/doc MinHash, 2.22 ms/doc SimHash, 0.61 ms/doc quality, 1.5 MB/s eval shingles;
Python SA-IS 700 KB/s. Existing C++ SA-IS/ENA numbers are quoted from
`wt-v3/research/EXP-CPU-GATES-RESULT.md`.

Not done here: full 1.2 GB eval-overlap scan, C++ SA-IS CLI wrapper, classifier trained
on real public labels, verified pipeline run over public code/math/agent sources, and the
50M-token paired A/B runs (GPU held by HBS E64/LeJEPA). Next step is to run the full
overlap scan and the three arms once the GPU is free, recording manifests before launch.

# Tokenizer 64k vs 32k: measured decision

**Date:** 2026-12-11. CPU only. No existing tokenizer overwritten.
Reproduce: `.venv/bin/python tools/train_tokenizer64k.py` (writes
`tokenizer64k_atomic.json` + `research/tokenizer64k-measurement.json`;
raw numbers in that JSON).

**Recommendation: adopt the 64k candidate for the next pretrain, conditional
on the final-mix retrain gate in §5.** Gate as pre-registered: fertility gain
**11.0%** ≥ 5% and parameter cost **+2.19%** ≤ 3%. Both pass on the primary
measurement. Two caveats are load-bearing and stated in §2/§4: part of the
11% is corpus-match (the shipped 32k was not trained on this corpus), and
fertility is not BPB.

---

## 1. Candidate: how it was trained

- **Sample:** decoded text from `data-token-hard15/train.bin` (2,000,000,000
  uint16 tokens measured on disk at
  `/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e/data-token-hard15/train.bin`).
  60 chunks of 1M old tokens evenly strided over the full stream, topped up
  to **210.1 MB of text** (63 chunks). A 30M-token RU-heavy zone
  (offsets 1,895M-1,925M, see §2) was excluded from sampling.
  The 13 special-token strings of the 32k atomic file were replaced by
  `\n\n` in the sample (22 occurrences) so BPE spends no merges spelling
  a marker.
- **Settings copied from `tokenizer32k_atomic.json`** (verified equal in
  the written JSON): Sequence pre-tokenizer `[Split(GPT-2 regex, Isolated),
  ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=False)]`,
  NFC normalizer, ByteLevel decoder, `byte_fallback=True`.
  Trainer: `BpeTrainer(vocab_size=65527, min_frequency=2,
  special_tokens=[<pad>, <s>, </s>], initial_alphabet=ByteLevel.alphabet())`
  — the same recipe shape as `app/src/dormouse/data/tokenizer.py:145-197`.
  BPE training took **75 s**; the whole measurement script 271 s.
- **The uint16 adjustment (why the base is 65527, not 65536).** Corpus bins
  store ids as uint16: `MAX_VOCAB = 65_536` in
  `app/src/dormouse/data/tokenizer.py:79`, refusal at `:179-183`;
  `configs/train138m.toml:51` `dtype = "uint16"`. A 65536-row BPE plus
  markers on top puts marker ids at 65536+, which do not fit uint16.
  The base is therefore 65527 rows (65,268 merges) and the nine markers
  take ids 65527-65535: **final vocabulary exactly 65,536**, max id 65535.
  Cost of the adjustment, measured: heldout tokens 2,795,941 vs 2,795,932
  for the 65536-base trial (+9 tokens).
- **Markers** (`STRUCTURAL_MARKERS`, `tools/agentic/protocol.py:48-58`, in
  list order; no `<pad>/<s>/</s>` duplicates, no dead `<|result|>` row —
  a fresh vocabulary has no checkpoint carrying it):

  | id | marker |
  |---:|---|
  | 65527 | `<\|user\|>` |
  | 65528 | `<\|assistant\|>` |
  | 65529 | `<\|end\|>` |
  | 65530 | `<\|tool\|>` |
  | 65531 | `<tool_call>` |
  | 65532 | `</tool_call>` |
  | 65533 | `<\|system\|>` |
  | 65534 | `<\|think\|>` |
  | 65535 | `<\|/think\|>` |

  `<pad>/<s>/</s>` keep ids 0/1/2. Every marker encodes to exactly its id
  and round-trips (gate tests, §8).
- **File:** `tokenizer64k_atomic.json`, 4,767,431 bytes,
  sha256 `bf7a585a9e63e4af537e9a36662a5aadc224361d8392a65fa4b0db93426d4997`.
  Vocab rows 65,527 + 12 added tokens (3 base specials + 9 markers);
  `get_vocab_size(with_added_tokens=True) == 65536`.

## 2. Fertility A/B on identical held-out text

Primary heldout: decoded `data-token-hard15/heldout.bin` — **11,423,531
bytes**, 3,141,973 tokens on disk. Neither tokenizer's training sample
includes it (the candidate sampled `train.bin` only; the shipped 32k's
corpus also excludes `heldout.bin` by construction). Sanity: re-encoding
the decoded heldout with the shipped 32k gives 3,141,972 tokens (−1 vs
disk). Composition warning: this heldout is EN/math/code with Cyrillic
0.01% of chars — it is not the full pretrain mix, so the RU slice below
is separate.

| heldout (11,423,531 B) | tokens | tok/byte | byte/tok | encode tok/s* | distinct ids |
|---|---:|---:|---:|---:|---:|
| shipped 32k atomic (32,778) | 3,141,972 | 0.27504 | 3.6358 | 197,751 | 18,709 |
| **64k candidate (65,536)** | **2,795,941** | **0.24475** | **4.0858** | **225,003** | 43,875 |
| 32k retrained on same 210 MB sample | 2,928,426 | 0.25635 | 3.9009 | — | — |

**64k vs shipped 32k: −11.01% tokens, +12.38% bytes/token.** That is the
pre-registered gate comparison (the inertia choice in
`research/NEXT-MODEL-DATA.md` §1 is the shipped file).

*Encode tok/s = single-string `encode` of the whole heldout, run-3
values; across three runs of the same measurement the 64k figure ranged
181k-261k tok/s (machine load), `encode_batch` over docs measured
1.60M tok/s (64k) vs 1.84M tok/s (32k), 20 threads.

### Decomposition: how much is vocab, how much is corpus-match?

The same-sample 32k control (same 210 MB, same recipe, vocab 32,768)
exists to split the 11.01%:

- Pure vocab effect on this heldout slice: 64k vs control32 = **−4.52%
  tokens** (below the 5% gate line on this slice alone).
- Corpus-match effect: control32 vs shipped32k = −6.80% tokens. The
  shipped 32k was trained on a different, older corpus (its first merges
  are Cyrillic byte pairs; it behaves like a RU-leaning general corpus),
  not on hard15. Retraining *either* size on the target corpus captures
  this part; only the 64k captures both parts.

### RU slice (reserved zone, excluded from the candidate's sample)

6.9 MB of text from hard15 train offsets 1.90B-1.92B, kept in 200k-token
chunks with >35% Cyrillic chars. The shipped 32k *did* train on this
text (its corpus is the full stream); the candidate and control did not.

| RU slice (6,895,342 B) | tokens | byte/tok |
|---|---:|---:|
| shipped 32k atomic | 1,200,000 | 5.7461 |
| 64k candidate | 1,301,370 | 5.2987 |
| 32k same-sample control | 1,501,474 | 4.5924 |

Headline vs shipped: **+8.45% tokens (worse)** — an artifact, proven by
the control: on identical training data the 64k beats the 32k on this
slice by **−13.33% tokens**. The shipped tokenizer's RU advantage is
data scale/coverage (trained on gigabytes including this zone), not
vocab size. Consequence for the final run: the production 64k must be
trained on the full final mix, not on a 210 MB sample, or its RU merges
will be exactly this undertrained. (BPE merge lists are prefix-ordered
on a fixed corpus, so at equal training data a 64k cannot lose to a
32k on any slice; the control confirms the direction on both slices.)

External/BEST slice: `research/BEST-DATA.md` landed during this run
(research only — its FineWeb-Edu/DCLM/StarCoderData streams are not
downloaded, and no sample file or `data-best*` corpus exists on disk),
so no external fertility slice could be added; nothing was downloaded.
The §5 final-mix re-check is where the BEST mix gets measured. Note
BEST-DATA §5 step 4 / gate list still names `tokenizer32k_atomic.json`
and vocab 32778 — that line must move to the retrained candidate's
sha and 65536 if this decision is adopted.

## 3. Cost side

Factored embedding (`src/dormouse_train/model/embed.py:44-47`):
`a[vocab,128]`, tied head, `embed_rank=128`. Base total 191,351,292 is
quoted at vocab 32,768 (`configs/train138m.toml:9-14`).

| | embed `a` params | total params | Δ vs atomic-32k |
|---|---:|---:|---:|
| 32k atomic (32,778) | 4,195,584 | 191,352,572 | — |
| **64k candidate (65,536)** | **8,388,608** | **195,545,596** | **+4,193,024 (+2.19%)** |

- **Gate: +2.19% ≤ 3% — pass.**
- Export size at the quoted 2.17 bits/param average:
  4,193,024 × 2.17 / 8 = **1.14 MB** (1.08 MiB) larger. (At the config's
  2-bit factor storage: 1.05 MB.)
- Context: bytes/token 3.6358 → 4.0858 on heldout, so a fixed
  2,048-token window sees **7,446 → 8,368 bytes (+12.4%)**. Equivalently
  the same byte budget costs 11.0% fewer tokens.
- Chinchilla point moves with params: 20 × 195,545,596 = **3.91B**
  tokens seen (was 3.83B at 191M).

## 4. BPB honesty: what fertility does not prove

Fertility is a compression fact about the tokenizer, not a model-quality
fact. Fewer tokens per byte improves BPB *only if* per-token loss does
not rise to compensate — and it usually rises somewhat: each token
carries more bytes, the output distribution has 2× the classes, and
the 4.19M extra embedding rows are trained from the same token budget.
The pre-measurement estimate in circulation (32k→64k ≈ −0.086 BPB,
later table ~0.18) was labelled estimate-only and uncontrolled; a
repo search this session found no in-repo artifact behind either
number, so both stay **unverified**.

Honest expectation range, given the measured −11% tokens at fixed
bytes: BPB gain somewhere between **0 and roughly the fertility gain**
(−0.15 at a BPB ≈ 1.37 whole-stream baseline,
`research/BENCHMARKS.md:59`), with the sign not guaranteed at fixed
params/compute. What would actually prove it: twin short pretrain runs
— identical byte corpus, identical steps/compute, only the tokenizer
(and `model.vocab`) differs — scored by BPB on a common heldout with
a recomputed bytes denominator (NEXT-MODEL-DATA §5 G2/G3). That is out
of scope here; nobody should quote a BPB number for 64k until it runs.

## 5. Recommendation and gates

**Adopt 64k** (`tokenizer64k_atomic.json` shape: BPE base 65,527 + 9
markers = 65,536) for the next pretrain:

- Fertility gate: **−11.01% tokens ≥ 5% — pass** (primary comparison,
  §2). Disclosed decomposition: −4.52% pure-vocab on the EN/math
  heldout slice, −13.33% on the RU slice, remainder corpus-match.
  The 64k wins every same-data comparison we measured; the shipped
  32k wins only where it alone saw the training text.
- Cost gate: **+2.19% params ≤ 3% — pass**; export +1.14 MB.

**Final-mix gate (binding before any corpus is encoded):** retrain the
candidate on the FINAL chosen mix (from `research/BEST-DATA.md` when it
lands) at full scale — not this 210 MB sample — and re-run
`tools/train_tokenizer64k.py`'s fertility protocol on final-mix heldout
text, including a same-sample 32k control and a RU slice if the mix
carries RU. The shipped-32k token reduction must hold **within 1 point
of the measured −11.01% (i.e. ≥ 10.0% fewer tokens)**; if it does not,
the vocab decision reopens. The retrain changes the file sha: update
`EXPECTED_SHA256` in `tests/test_tokenizer64k.py` and this doc in the
same change. (This candidate file is the measured shape and evidence,
not a production tokenizer for a different mix.)

## 6. Owned-assets budget ceiling (no external sourcing assumed)

Unique tokens actually on disk, without double-counting:

- `data-token-hard15/train.bin`: 2,000,000,000 tokens (measured).
  `data-pretrain-bound/train.bin` (319,775,678) shares its first
  document with hard15 (first 793 tokens identical, then diverges) —
  treated as a repackaging of the same pool, **not additive**.
- Chat: `data-chat/train.bin` 480,205 tokens.
- Agent/synthetic: `data-agentic-special/train.bin` 1,112,516 +
  fix2 oracle synthetic 164,540 (63,980 + 100,560, inside
  `data-posttrain-fix2`) = 1,277,056. (The atomic 236,401-token stream
  and fix2's other components are subsets of these — not additive.)

At NEXT-MODEL-DATA epoch caps (web/code ≤2, chat/agent ≤4):

- At the §2 shares (72/18/6/4) the binding constraint is chat:
  480,205 × 4 / 0.06 = **32.0M seen tokens total** — the share mix is
  infeasible from owned assets by ~30-100×. Agent caps at 127.7M total.
- Reweighted to owned supply (web/code-dominated): hard15 unique at
  64k ≈ 2.0B × 0.8899 ≈ **1.78B tokens** (heldout-ratio estimate);
  ×2 epochs = **3.56B seen** + structured ×4 ≈ 6M ≈ **3.57B seen
  tokens achievable from owned assets alone**, at ≈99.8% web/code.
  One epoch: ≈1.79B seen. Synthetic generation (fix2-style oracle
  families) is the owned lever that raises the chat/agent ceiling;
  external sourcing is the BEST-DATA track's question, not assumed here.

## 7. Re-encode cost for existing corpora (measured speeds)

Decode old stream at 1.75M tok/s (measured), encode new at 225,003 tok/s
single-string (1.60M tok/s `encode_batch`, 20 threads). New-token counts
use the heldout ratio 0.8899 (slice-dependent, ±control spread §2).

| corpus | old tokens | new tokens ≈ | decode+encode, single proc | encode_batch only |
|---|---:|---:|---:|---:|
| hard15 train | 2,000,000,000 | 1,779,736,420 | 0.32 h + 2.20 h = **2.52 h** | 0.31 h |
| data-pretrain-bound train | 319,775,678 | 284,558,210 | 0.05 h + 0.35 h = **0.40 h** | 0.05 h |
| fresh 3.83B-token build from raw | — | 3,830,000,000 | **4.73 h encode** | 0.66 h |
| fresh 3.91B (new Chinchilla) build | — | 3,910,911,920 | **4.83 h encode** | 0.68 h |

Single-process encode tok/s varied 181k-261k across runs; treat the
single-proc hours as ±30%. Corpus builders that encode per-document in
a Python loop pay the single-proc column; `encode_batch` sharding
(q.v. NEXT-MODEL-DATA §1.3) pays the right column.

## 8. Gate tests

Implemented now: `tests/test_tokenizer64k.py` (39 tests with
`test_structural_tokens.py`, passing 2026-12-11):

- `test_candidate_vocab_fits_uint16_exactly` — base 65,527,
  with-added 65,536.
- `test_candidate_marker_ids_are_the_top_nine` (parametrized over
  `STRUCTURAL_MARKERS`) — pinned ids 65527-65535, one id each,
  decode round-trips.
- `test_candidate_base_specials_keep_their_ids` — `<pad>/<s>/</s>` = 0/1/2.
- `test_candidate_has_no_dead_result_row`.
- `test_candidate_encode_never_exceeds_uint16`, `..._round_trips_mixed_text`.
- `test_candidate_file_sha_is_pinned` — sha above; a final-mix retrain
  must update it deliberately.

To add at corpus-build time (same gates as NEXT-MODEL-DATA §5, 64k
values): G1 manifest `tokenizer_sha` == candidate sha (updated pin);
G5 marker counts recomputed from the written bin, every marker ≥1,000
(think/tool ≥100k at mix scale), no id ≥ 65,536; G6
`model.vocab == 65536 == max_id+1` across tokenizer/config/manifests;
fertility re-check per §5 (`tools/train_tokenizer64k.py` on final-mix
heldout, ≥10.0% token reduction vs shipped 32k, control32 reported).

## Appendix: evidence index

- Script: `tools/train_tokenizer64k.py`; raw measurement:
  `research/tokenizer64k-measurement.json` (sample 210,129,848 B,
  63 chunks, BPE 75.3 s, control32 67.2 s, total 270.9 s).
- Candidate: `tokenizer64k_atomic.json` (sha §1). Same-sample 32k
  control (throwaway): `/tmp/opencode/tokenizer32k_same_sample.json`.
- Settings parity: pre_tokenizer/normalizer/decoder JSON-equal to
  `tokenizer32k_atomic.json`; merges 65,268 vs 32,509.
- Sources: hard15 train/heldout on `/mnt/e43497ab-…/data-token-hard15/`;
  no external data read or downloaded.

# Tokenizer v4: 128k byte-level BPE on Corpus v3 bytes (64k same-recipe control)

**Date:** 2026-12-25. CPU only, no git commit, no existing tokenizer overwritten.
**Script:** `tools/train_tokenizer_v4.py`
**Raw numbers:** `research/tokenizer-v4-measurement.json`
**Files:** `tokenizer128k_v4.json` (11 MB, vocab 131,072), `tokenizer64k_v4.json` (4.8 MB, vocab 65,536).

## Recipe

- **Sample:** 205,361,482 bytes in 147 chunks, strided over `[0, 880 MB)` of
  `data-bytes-v3/train.bytes` (the 900–930 MB measurement slice is excluded),
  each chunk trimmed to newline boundaries (no line cut), 69,021 special-marker
  literals replaced with `\n\n` so BPE spends no merges on markers.
- **Settings:** identical to `tokenizer32k_atomic.json` / `tokenizer64k_atomic.json`
  (NFC normalizer, GPT-2 `Split(Isolated)` + ByteLevel pre-tokenizer,
  ByteLevel decoder, `byte_fallback=True`), `BpeTrainer(min_frequency=2,
  initial_alphabet=ByteLevel.alphabet(), special_tokens=[<pad>, <s>, </s>])`.
- **Vocab shape (uint16 ceiling respected for 64k; 128k needs uint32):**
  - `tokenizer64k_v4.json`: base 65,527 + 9 `STRUCTURAL_MARKERS` = **65,536**,
    ids 65527–65535 (`<|end|>` = 65529). Train 17.6 s.
  - `tokenizer128k_v4.json`: base 131,063 + 9 markers = **131,072**,
    ids 131063–131071 (`<|end|>` = 131065). Train 20.0 s.
  - Both round-trip a 100 kB eval prefix; every marker encodes to one id.
- **sha256:** 64k_v4 `c43b87507573d29180b0632d8ef6337235ee87e9192fdff5f1bdf76c40c1e275`;
  128k_v4 `959d2d14b08bb387580deeb81152f8395b9d75b350ce6a1770540cc8c1c1f898`.

## Bytes/token (single-string encode; bigger is better)

| tokenizer | vocab | offset 900 MB, 30 MB | tail 30 MB | eval-contract-heldout (601,884 B) |
|---|---:|---:|---:|---:|
| `tokenizer32k_special.json` | 32,773 | 3.772 | 3.647 | **4.591** |
| `tokenizer64k_atomic.json` | 65,536 | 4.261 | 4.140 | 4.862 |
| `tokenizer64k_v4.json` (same recipe) | 65,536 | 4.178 | 4.039 | 4.883 |
| **`tokenizer128k_v4.json`** | **131,072** | **4.346** | **4.210** | **5.048** |
| quoted reference 32k | — | *3.581* | — | *4.591* |
| quoted reference 64k_atomic | — | *4.045* | — | *4.832* |

Token reductions (same slice, same encode call):

| comparison | offset 900 MB | tail 30 MB | eval-contract |
|---|---:|---:|---:|
| 128k_v4 vs 32k_special | **−13.2%** | **−13.4%** | **−9.0%** |
| 128k_v4 vs 64k_atomic | −1.95% | −1.66% | −3.67% |
| 128k_v4 vs 64k_v4 | −3.86% | −4.05% | −3.26% |
| 64k_v4 vs 64k_atomic | +2.0% (worse) | +2.5% (worse) | −0.4% (better) |

## Findings

- **Eval slice matches the quoted 32k anchor (4.591)**; our measured
  `offset 900 MB` 32k value is 3.772 (not 3.581) and 64k_atomic 4.261 (not
  4.045), so absolute reference numbers came from a different slice/offset.
  Use the same-run columns above for the relative comparison.
- **128k buys +2.0% (train slice) to +3.8% (eval) B/token over 64k**, and
  +10–15% over 32k. Diminishing returns relative to 32k→64k (+13%/+5.9% here).
- **64k same recipe vs shipped 64k_atomic:** matches recipe/settings exactly
  but lands −2% B/tok on the two train slices and +0.4% on eval — it saw only
  205 MB of `train.bytes`, while 64k_atomic saw 210 MB of hard15; difference is
  corpus match, not recipe. Do not treat 64k_v4 as a drop-in production file
  without a final-mix retrain (as TOKENIZER-64K-DECISION §5 already requires).
- **Cost/risk of 128k:** vocab > 65,536 means **uint16 corpus bins and
  model dtype no longer fit**; `data-corpus-v4` bins are uint32 LE. Factored
  embedding `a[131072,128]` adds 8.39M params vs 64k (total ~203.9M,
  +4.3%; vs 32k +6.6%). Logits/head work doubles over 64k. Tokenized Corpus
  v3 (550M tokens) would cost ~2.2 GB at uint32 vs 1.1 GB at uint16.
- **128k tokenizer is not production-adopted pending a twin BPB run**; fertility
  is not BPB. Training sample is 205 MB of raw bytes; RU share is whatever that
  slice contains — a full-mix retrain at scale (≥1 GB) is the real candidate.

## Re-encode / download cost estimates (measured)

- Encode this 205 MB sample/measure script: 196 s total, of which 2× BPE train
  38 s; single-thread encode ~17–24 s per 30 MB (~250–330 kB/s text,
  ~1.3–1.5M tok/s equivalent only with batch).
- Re-tokenizing Corpus v3 (550M tokens at 32k) with 128k: decode 32k + encode
  128k; `encode_batch` at ~1.6M tok/s → ~5 min encode + ~5 min decode at 20
  threads, or ~45–90 min single-process. Raw text is already on disk
  (`data-corpus-v3` bins / decoded bytes), so no redownload needed.
- Building v4 new-data pool from already-downloaded shards took minutes (see
  `research/CORPUS-V4-POOL.md` for exact timings/sizes).

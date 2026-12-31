# FUND-retrieval-native: exact external stores as a first-class decoder path

Researcher F10, 2026-12-18. Read-only desk study; no GPU, no code edits, no git.
Tags: `[MEASURED]` local measurement in this repo; `[ESTIMATE]` arithmetic from stated inputs; `[PAPER]` primary literature, not reproduced here; `[DESIGN]` unbuilt proposal. No citation is invented; arXiv IDs were checked via websearch.

## 0. Measurement basis

- Card: 1x RTX 5070 Ti 16 GB, 729 GB/s HBM, 48-thread EPYC, 125 GiB RAM [MEASURED platform / given].
- Model: 649,638,543 params, 15 layers d1280, 10 KDA + 5 GQA layers, ternary weights + nvfp4 GEMMs [MEASURED].
- Training: 8192 tokens/step (4x2048), 0.8957 s/step at step 3999, 9146 tok/s; eval BPB 3.869 at 32.7M tokens [MEASURED]. 9146 tok/s is batched step throughput, not batch-1 decode latency; batch-1 GPU decode is unmeasured [MEASURED / ESTIMATE].
- Forward matmul 1.373 GFLOP/token; actual training matmul 5.490 GFLOP/token [ESTIMATE from shapes, journal cross-check]. Frontier compute gap 1e4-1e5x [given ESTIMATE].

## 1. Thesis and honest maximum

A retrieval-native brain keeps atomic facts and episodes in exact external stores (exact key -> record; value stored as verbatim token ids plus provenance) and wires them into the decoder as a first-class path: block-cached gated cross-attention over retrieved records and a copy/pointer head for atomic values. The parametric 650M network learns only language, when to query, disambiguation of candidate sets, and composition; the stores hold knowledge.

The economic case is real but bounded. The store costs zero marginal FLOP per fact to write, while the gradient arm needs 411,400 training tokens at 20k facts versus 24,001 for the store [MEASURED]. The 650M model's ~2-bit weights are ~162 MB [ESTIMATE]; 125 GiB RAM is ~826x that bit capacity [ESTIMATE]. External memory can make the storage term nearly free (10x-10^3x on fact-storage axes; raw capacity 1.8B exact facts in 14.4 GB [ESTIMATE]) and literature shows 25x-50x parameter substitution on knowledge QA [PAPER: RETRO, Atlas, kNN-LM].

It does not make reasoning free. On open-domain trivia/fact QA, recall dominates and retrieval can replace a large parameter budget. On math, code, multi-hop, GPQA and most MMLU-Pro items, inference over retrieved premises dominates; retrieval supplies facts, not the derivation. No universal knowledge/reasoning percentage exists. The defensible target is a small reasoner with near-perfect, auditable recall, not a frontier replacement. The 1e4-1e5x compute gap is untouched by memory.

## 2. Arithmetic

### 2.1 Capacity vs parameters

| Quantity | Value | Tag |
|---|---:|---|
| RAM raw | 125 GiB = 134.2 GB = 1.074e12 bits | [ESTIMATE] |
| uint16 token capacity | raw 67.1B tokens if fully dedicated; setting working budget ~29B tokens = 58 GB | [ESTIMATE] |
| Episode capacity | 29B uint16 tokens = 113M episodes of 256 tokens | [ESTIMATE] |
| 650M model bits at ~2 bits/param | 1.30e9 bits = 162 MB; 125 GiB = 826x weight bit capacity | [ESTIMATE] |
| RAM parameter-equivalent | 537B params at 2 bits, 679B at 1.58 bits, 67B at 16 bits; bit count, not capability | [ESTIMATE] |
| Exact facts, bytes-limited | 3.8 B/fact -> 35.3B facts raw bytes; keys cap the real number | [ESTIMATE] |
| CodedFacts key capacity | 1M entities x 20 relations = 20M keys (80 MB); 16M entities x 110 relations = 1.8B keys at 8 B/fact = 14.4 GB | [ESTIMATE] |
| CodedFacts local probe, 1M facts, dim32 | 3.61 MB total = 3.61 B/fact including codebooks; entries 2 B/fact | [MEASURED] |
| Local linker at 200k facts | IDF: canonical 1.000, typo 0.995, abbrev 0.074, paraphrase 0.690; gradient: 1.000, 0.9995, 0.012, 0.670 | [MEASURED] |
| Local 1M-fact abbreviation | 0.041; `F. Last` group ~21 entities at 100k entities, 1/21 = 0.048 | [MEASURED] |

### 2.2 Per-token cost on our card

The model is 109 us/token amortized at 9146 tok/s, or 28.0 ms per 256-token block [MEASURED arithmetic]. Exact scan uses d=64 int8 keys = 64 B/key and 128*N FLOP per query. Bandwidths used: 729 GB/s HBM, ~300 GB/s EPYC RAM (assumed), ~64 GB/s PCIe 5 x16 (assumed) [ESTIMATE].

| Retrieval path | Per query/block | Cost vs model | Tag |
|---|---:|---|---|
| Exact scan, 262k keys (16.8 MB) | 0.0335 GFLOP; measured CPU NumPy 0.94 ms/query (256 queries 0.240 s); 23 us VRAM, 56 us RAM, 0.26 ms PCIe | per-token 0.21x VRAM to 8.6x CPU; per-256-block negligible | [MEASURED CPU] / [ESTIMATE] |
| Exact scan, 1M keys (64 MB) | 0.128 GFLOP; 88 us VRAM, 0.21 ms RAM, 1.0 ms PCIe | 0.3%-3.7% of 28 ms block; 0.036% of 351 GFLOP block; 2.3 GB/s = 0.3% HBM at 35.7 blocks/s | [ESTIMATE] |
| Exact scan, 10M keys (640 MB) | 1.28 GFLOP; 0.88 ms VRAM, 2.1 ms RAM, 10 ms PCIe | 3%-36% of block; 23 GB/s = 3% HBM | [ESTIMATE] |
| Exact scan, 100M keys (6.4 GB) | 12.8 GFLOP; 8.8 ms VRAM, 21 ms RAM, 100 ms PCIe | 31%-3.6x block; 228 GB/s = 31% HBM in VRAM, over RAM/PCIe budget | [ESTIMATE] |
| IVF, 262k real KDA keys | p=64: recall@1 1.000 at 3.79% scan, wall 1.518 s vs exact 0.240 s (6.3x slower); p=16: 0.910 at 0.75% scan, 0.044 s (5.4x faster) | gate passes on scan, not wall; GPU unmeasured | [MEASURED CPU NumPy] |
| Mention lexical candidate lookup | inverted char-ngram/pattern index, K<=32 candidates | microseconds for 1M facts; negligible | [DESIGN/ESTIMATE] |

### 2.3 Measured break-evens and reachable factors

| Result | Number | Tag |
|---|---:|---|
| 20k facts, tokens to 50% on 1k heldout | gradient 411,400 vs store 24,001 = 17.1x; warmup20 319,195 vs 12,478 = 25.6x; controls: shuffled 0.2% true / 99.9% shuffled, gate0 0.1%, leak 0/1000 | [MEASURED] 1 seed |
| Gradient on the 1k eval facts alone | 8,193 tokens, 2.9x sooner than store; store loses at 1k; new relation/pair 0.0% | [MEASURED] |
| Break-even facts (interpolated, not measured) | canonical ~1,745; paraphrase ~5,682 (IDF p=0.678) or ~5,822 (gradient p=0.670); abbreviation p=0.041 -> none | [ESTIMATE from cited curves] |
| Extrapolated 200k-fact ratio | 39x paraphrase, 176x oracle by report's curve (not re-measured; upper estimate) | [ESTIMATE] |
| KeyStore in pretrain, 6.144M tokens | BPB 1.450830 -> 1.429269, -0.0216; zero-read 1.456770, -0.0275; speed -2.2%; gate margin 0.0016; store 34.8 KB | [MEASURED] 1 seed |
| CodedFacts 17x audit | exact codebook + shuffled/gate/leak controls pass; 17.1x recomputed, range 17-26x; interface cost ~24k tokens; oracle IDs, 1-token values | [MEASURED] caveats |

Reachable factors:

- 10x-26x: measured at 20k facts on training tokens to 50% [MEASURED, 15M model, 1 seed]; not yet an end-to-end BPB or frontier-capability claim.
- 10^2x-10^3x: at 200k-1.8B facts if linking p stays >=0.9 and multi-token values work; store write is O(1) FLOP, exact read O(1). Matching 1.8B facts by gradient at ~20.6 tok/fact = 37B tokens = 47 days on our card at 9146 tok/s [ESTIMATE]. This is a storage-axis factor.
- 10^4x-10^6x: only on raw write FLOPs/tokens per fact (zero-FLOP assignment versus gradient) and raw capacity (826x weight bits); not capability. The 1e4-1e5x frontier compute gap is not reduced.

## 3. Primary literature

All rows are `[PAPER]`: author-reported results, not locally reproduced. Benchmarks and protocols differ; treat exact numbers as directional.

| Paper | What it shows | Limit / uncertainty |
|---|---|---|
| Lewis et al. 2020, RAG, arXiv:2005.11401 | Dense Wikipedia index + parametric seq2seq; SOTA on 3 open-domain QA tasks, more factual/specific generation; index hot-swappable | Retrieved texts are placed in context; no exact fact table; 2020 setup |
| Guu et al. 2020, REALM, arXiv:2002.08909 | Unsupervised retriever pretraining via masked LM; +4-16% absolute on open-QA over prior methods | Document retrieval; joint training cost; not exact key lookup |
| Karpukhin et al. 2020, DPR, arXiv:2004.04906 | Dense dual-encoder beats BM25 by 9-19 pts top-20 accuracy; higher retrieval precision raises end QA | Passage-level top-k; reader still needed |
| Borgeaud et al. 2022, RETRO, arXiv:2112.04426 | 2T-token database, frozen BERT retriever, chunked cross-attention; comparable to GPT-3/Jurassic-1 on Pile with 25x fewer params; constant gain 150M-7B | WikiText-103 gain partly from test overlap (authors' own caveat); ~10x param-equivalence, not 1e4x |
| Khandelwal et al. 2020, kNN-LM, arXiv:1911.00172 | 247M LM + datastore: 18.65 -> 15.79 test PPL with continuous cache (16.12 kNN alone); 100M-token LM + 3B datastore beats 3B-trained; helps rare/factual tokens | Per-token nearest-neighbor search is expensive; datastore from training distribution; interpolation λ; no exact addressing |
| Wu et al. 2022, Memorizing Transformers, arXiv:2203.08913 | Non-differentiable kNN memory of past KV pairs up to 262K tokens; comparable to ~5x params; test-time new functions/theorems | Long documents only; memory cleared per document; distribution shift/staleness; stores model KV, not verbatim facts |
| Lample et al. 2019, Product Keys, arXiv:1907.05242 | Product-key memory up to ~1B slots, exact NN, 12-layer memory model beats 24-layer at ~2x inference speed; 1M table 17.98 vs 16k 22.80 PPL | Learned keys trained by gradient, not assignment; load balancing required (local collapse without) |
| Izacard et al. 2022, Atlas, arXiv:2208.03299 | 11B retrieval model with 64 examples beats 540B PaLM on NQ (~42.4 vs ~39.6); MMLU 5-shot 43.4 vs closed T5-11B 36.1 | Jointly pretrained retriever + 11B reader; not a 650M reader; indexing/training cost |
| Roberts et al. 2020, How Much Knowledge Can You Pack, arXiv:2002.08910 | Closed-book T5-11B NQ 34.5, WebQ 37.4, TQA 50.1; DPR open-book ~41.5/42.4/57.9; closed-book scales with params to 11B | Open-book includes retrieval + reader; EM undercounts generative answers; no exact-store control |
| Allen-Zhu & Li 2024, Physics 3.1, arXiv:2309.14316 | Controlled bios: knowledge augmentation raises QA 9.7% -> 96.6%; without augmentation, memorized facts are 0% extractable | Synthetic biographies; shows extraction is separate from storage |
| Liu et al. 2023, Lost in the Middle, arXiv:2307.03172 | Long-context QA is U-shaped; middle position can score below closed-book (GPT-3.5 56.1%); reader saturates before retriever recall | Reader/model dependent; motivates dedicated gated path over text dumping |
| De Cao et al. 2021, GENRE, arXiv:2010.00904; Ayoola et al. 2022, ReFinED, arXiv:2207.04108 | Generate entity names or single-pass context scoring instead of atomic classifier; context-rich linking with small memory; ReFinED 60x faster | Entity-linking benchmarks; not exact fact stores |
| Packer et al. 2023, MemGPT, arXiv:2310.08560; Gutierrez et al. 2024, HippoRAG, arXiv:2405.14831 | Tiered paging / graph PPR for episodic memory; HippoRAG up to 20% multi-hop gain, 10-30x cheaper and 6-13x faster than iterative retrieval | MemGPT relies on strong function-calling LLM; HippoRAG needs OpenIE and LLM calls; a 650M model cannot self-direct reliably |
| Khattab & Zaharia 2020, ColBERT, arXiv:2004.12832 | Late interaction: 170x faster and 14,000x fewer FLOPs/query than BERT reranker at competitive ranking | Passage search, not exact table; multi-vector storage cost |

## 4. New mechanism: Late-Binding Store (LBS)

Three coupled pieces, all `[DESIGN]`:

1. Surface-to-candidate-set index. Normalize the mention; inverted index over canonical names, aliases, char 3-5grams, and structured pattern keys (initial + last name). Return all compatible entity IDs up to K=32-64 with exact/lexical scores. Never return a top-1 guess from a static centroid. The measured abbreviation failure is a top-1 information ceiling (`F. Last` shared by ~21 entities at 100k; 0.041 ~ 1/21), not a recall@21 ceiling: if every matching entity is indexed, candidate recall at K>=class size is ~1 by construction [ESTIMATE/DESIGN].
2. Candidate cards plus decoder-side disambiguation. Fetch for each candidate one card: canonical name, type, and up to r exact facts/descriptors read from the store. The 650M decoder scores or attends over the K cards in sentence context (small pointer/reranker head), selects an ID or abstains. Mention detection and relation selection can be model tokens; the store never accepts an unknown key. Linking becomes a small reasoning step over read candidates, trained on disambiguation only, not on memorizing all facts.
3. Block-cached exact-record cross-attention plus copy head. After binding, fetch the exact record value as verbatim token ids (multi-token supported), encode it once into a compact KV packet, and let one or two gated cross-attention layers (RETRO-style placement) read the packet for the next B=64-256 tokens. A copy head can force or emit stored value tokens for atomic records. Retrieval runs at mention/block boundaries, not per token; cache is keyed by (model version, record id) and invalidated on weight update. No text concatenation, no re-prefill, no 64d lossy value projection; records live in RAM/disk, hot packets in VRAM.

Why the cost can be negligible:

- Linking lookup is O(1) inverted-index work per mention; K=32 card rerank is <0.1% of block FLOPs [ESTIMATE].
- Block-cadence exact scan at 1M keys d64 int8 is 64 MB/block = 0.088-1.0 ms = 0.3-3.7% of the 28 ms 256-token block, and 0.3% of HBM bandwidth [ESTIMATE]. At 10M keys it is 3-36% of block time; above ~10M keys require a hot VRAM tier or hierarchical candidate index. Unoptimized IVF is not the answer: 6.3x slower wall at its passing operating point [MEASURED].
- The hard ceiling is not lookup, it is reader capacity and ambiguity: 650M attention must still consume K cards and retrieved records; Lost in the Middle and Atlas show reader limits [PAPER].

Invariants:

- I1 Candidate completeness: every mention with a stored gold entity returns it in the candidate set; oracle scans the full index; no nearest-match fallback.
- I2 Exactness/provenance: stored value bytes/token ids returned bit-identically; every copy carries record id and hash; missing key raises or abstains.
- I3 No leakage: shuffled-store accuracy vs true <=1% and match-to-shuffled >=95%; gate=0 or no-read <=1%; value token in prompt 0 on the leak suite.
- I4 Causality: block-causal writes; a record written at t is invisible to queries <t.
- I5 Abstention: ambiguous, low-margin, missing, or unknown relation => abstain; report coverage and accepted accuracy separately.
- I6 Counters/cost: reads and card fetches >0 or run invalid; at most one retrieval per B tokens per layer; scanned bytes per block bounded.

External verifier (`verify/lbs/`, `[DESIGN]`, independent Python/NumPy oracle):

- Export store dump (ids, keys, value hashes/token ids), mention events (surface, context span, candidate set, chosen id, record ids, emitted tokens, gates, counters).
- Oracle enumerates all matching entities/keys for every mention and verifies candidate-set containment, exact record hash, copied-token equality when copy head fires, abstention on missing keys, causal timestamps, and controls I3.
- PASS requires candidate recall@K >=0.99, exact value match 100% on accepted reads, wrong-link rate on accepted <=0.02, controls pass. Any mismatch is a hard fail; a passing model self-report is not evidence.

## 5. Decisive cheap experiment (LBS-1)

Question: with candidate sets and decoder-side disambiguation, does linking stop being the break-even bottleneck, at negligible retrieval cost?

Data: existing synthetic CodedFacts ladder (1k/20k/200k/1M facts; entities share first/last tokens); add one disambiguating fact cue to each mention context so context can resolve `F. Last`; hold out entities, facts and surfaces. Include multi-token values (4-8 tokens). Real-text >=100k triples is explicitly a later prerequisite, not hidden here.

Arms (2 seeds for headline):

- A: prior IDF top-1 linker [MEASURED baseline].
- B: candidate-set index only, K sweep 1/4/16/32/64; no transformer.
- C: B + late-binding scorer over K candidate cards using mention+context (frozen 650M features + small cross-attention/pointer head; optional 650M adapter if frozen features fail).
- D: controls and multi-token arm: shuffled store, gate=0/no-read, missing key, prompt-leak, one-token vs 4-8-token value accuracy.

Cost: Stage 1 CPU-only, 0 GPU-h: build store/index, 4k eval mentions x 4 surface classes x K sweep, minutes. Stage 2 <=10 GPU-h (cap 50): cache frozen 650M features for ~50k training / 4k eval mentions plus candidate cards (few million tokens), train head on CPU, evaluate exact-copy end accuracy. No pretraining from scratch.

Pre-registered gates:

- G1 Candidate recall@K >=0.99 on canonical, typo, abbreviation and paraphrase at K<=32 (abbreviation cap 64; nonempty candidate coverage >=0.99).
- G2 End accuracy with exact read: >=0.95 canonical/typo, >=0.90 abbreviation, >=0.85 paraphrase; within 5 points of oracle-linked exact read; accepted wrong-link <=0.02; report abstention.
- G3 Break-even <=2,000 facts canonical and <=7,000 paraphrase mix with p>=0.85; >=10x token-to-50% at 200k facts [ESTIMATE from measured curves].
- G4 Cost: lookup+rerank <=1% block FLOPs and <=5% wall; exact scan at 1M keys per 256-token block <=5% block time; counters/controls pass.
- G5 Multi-token accuracy >=90% of one-token arm.

Kill criteria (in order):

- K1 If G1 fails on paraphrase at K<=64 or abbreviation at K<=32, kill the general late-binding claim; keep only canonical/keyed stores. Stop before any GPU spend.
- K2 If G2 abbreviation accuracy <0.50 at 200k facts or gain over top-1 <+0.30 absolute, kill "memory substitutes parametric facts through raw-text linking"; the bottleneck is decoder reasoning, not retrieval. Do not buy the real-text corpus.
- K3 If G4 fails (retrieval >20% block wall or >10% throughput), kill the first-class in-decoder path; fall back to offline candidate rerank.
- K4 If store benefit fails seed 2 or controls I3, kill.

Decision: run G1 CPU-only first. Only a G1 pass justifies the <=10 GPU-h Stage 2; only G1+G2 justify building a real-text >=100k triple corpus.

## 6. Falsification

- The strongest falsifier is ours: BPB 3.869 at 32.7M tokens is a language/data/compute deficit, not a fact-storage deficit; KeyStore's measured -0.0216 BPB (1 seed) is small and cannot close the ~0.967 BPB gap quoted for the 1.8B plan. If retrieval cannot move reasoning/code/math or broad BPB, memory is a knowledge add-on, not a new intelligence path.
- Literature cap: RETRO 25x params, Atlas 50x params vs 540B, kNN-LM 100M+3B datastore vs 3B-trained are 1-2 orders of magnitude on recall-heavy QA/LM; none shows 1e4-1e5x end-to-end. RETRO's WikiText-103 gain is partly test overlap [PAPER].
- Real text may break candidate sets: abbreviations, pronouns, implicit mentions, multilingual aliases, and metaphors can make K explode or context non-disambiguating. If real-text linking fails, the store is an ID-keyed database, not a general knowledge layer.
- Composition is not storage: joins, counting, multi-hop, temporal updates and arithmetic need iteration; a single exact lookup does not answer them. HippoRAG's graph/PPR gains [PAPER] add OpenIE and LLM calls that a 650M model cannot self-direct reliably.
- Economics can fail: break-even estimates are interpolations from 1k and 20k points, and the store loses at 1k facts; multi-token values, decoder gating and card rendering add token/wall cost not measured yet. KeyStore has one seed and a 0.0016 gate margin.
- Engineering falsifiers: stale keys after weight updates (Memorizing Transformers distribution shift), cache invalidation bugs, value-copy leaks, and counting errors; the external verifier and shuffled controls must stay mandatory.

## 7. Honest verdict

**CONDITIONAL GO** on the narrow mechanism: LBS (candidate-set linking + decoder-side late binding + block-cached exact-record attention/copy) directly attacks the measured bottleneck (top-1 abbreviation 0.041; paraphrase 0.67-0.69) instead of paying for it with a larger parametric linker. Its lookup/candidate cost can be negligible (inverted index O(1); 1M-key scan 0.3-3.7% of a 256-token block [ESTIMATE]), and it preserves exactness and provenance.

**NO** on the broad claim "small reasoner + perfect memory replaces frontier intelligence or closes the 1e4-1e5x compute gap." Honest maximum: memory makes factual knowledge storage nearly free (10x-10^3x on fact axes; 25x-50x parameter-equivalence on knowledge QA [PAPER]; 826x raw weight-bit capacity in 125 GiB [ESTIMATE]), but the 650M reasoner, its data, and composition remain the ceiling. Buy the CPU-only LBS-1 gate before any GPU hours or real-text corpus spend; a failure at G1/G2 is a clean, useful negative.

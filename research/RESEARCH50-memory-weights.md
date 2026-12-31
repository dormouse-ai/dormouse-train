# RESEARCH50 — Memory as weights: facts live outside attention

Question: for a 200M–3B model, where should facts live — gradient-trained
FFN rows, attention KV, a learned-address memory, or an exact-address store
written by assignment? This doc audits the local 17× claim, states a thesis,
and pre-registers one decisive write/read probe. No code in this doc is
claimed shipped; gates are pass/fail lines an implementer runs.

## 0. What is measured today (load-bearing facts)

| Fact | Evidence |
|---|---|
| Exact store reaches 50% on 1,000 held-out facts in 24,001 tokens vs 411,400 for gradient memorisation in a 20k-fact corpus (17.1×); warmup-20 recipe: 25.6× | `research/FACTS-PER-TOKEN.md:18-31`; recount from `runs/fact_store/summary.json` (`ratio_warmup10=17.14`, `ratio_warmup20=25.58`) |
| Controls: shuffled store → 0.2% vs true values but 99.9% match to shuffled values; gate=0 → 0.1%; value token in prompt 0/1000; counters `keystore_read` 63,000 / `write` 22,000 | `research/FACTS-PER-TOKEN.md:33-48` |
| Boundary: gradient trained on exactly the 1,000 eval facts wins in 8,193 tokens (2.9× sooner than the store); new relation / new pair → 0.0% | `research/FACTS-PER-TOKEN.md:40-56` |
| Written FFN rows (MemoryFFN, 4 product-key candidates): 99.93% on 10k held-out pairs, 0 FLOP write; top-1 only 90.17% (9.83% collisions); without load balancing the router collapses to 87.5 effective rows, 0.07% accuracy | `research/FACTS-IN-WEIGHTS.md:15-39` |
| Exact slot on real Wiki facts: 16,594 facts, calibrated read 100.0% held-out, empty-slot prior 6.75% (mask does not leak); product-key index alone misses 31.3% @100k facts, two-level 32768×32 misses 0 | `research/WRITTEN-WEIGHTS.md:115-142` |
| Memory-as-compute is a bad deal: MoE+memory −0.031 BPB but 7.6× slower; a memory read costs 21.04M FLOP vs 14.16M for the dense FFN beside it (1.49×); only 19 of 8,192 rows effective | `research/MEMORY-HALF-WORKS.md:7-53` |
| Memory-as-storage is cheap: 3.80 B/fact, 0 FLOP write — the two uses must not be conflated | `research/MEMORY-HALF-WORKS.md:73-80` |
| KeyStore in-pretrain ablation: −0.0216 BPB, zeroing the read costs −0.0275, only −2.3% speed; parity under CUDA graph (10 replays, Δ=0) | `research/SHIPPABLE-MECHANISMS.md:9-11` |
| In-context tier is separate: KeyStore NIAH 5/8 @4-bit (addressing 8/8, frozen-read ceiling 6/8); scan-only baseline 0/8 | `research/RETRIEVAL-WORKS.md:34-45,70-80` |
| Verified tokens are NOT a substitute: 2% verified data = +0.0041±0.0041 BPB (noise), 10% worse, precise-answer tasks at shuffled-key level; "verified token = 50 web tokens" is dead (≈1×) | `research/VERIFIED-DEAD.md:9-42` |
| Code that exists: `CodedFacts` exact `(entity,relation)` index, no nearest match, missing key raises (`src/dormouse_train/model/coded_facts.py:284-292,378-439`); `MemoryFFN` writable rows (`memory_ffn.py:94`); probe harness `tools/fact_store_experiment.py`, `tools/fact_store_analyze.py` | file refs |
| TECHNOLOGIES.md contains no fact-storage technology: its memory items are tape (§11, wired off, no quality number) and scan (§4). Fact storage lives in the research notes above, not in the shipped recipe | `research/TECHNOLOGIES.md:153-163,177-188` |

## 1. Audit of the 17× claim

Recomputed: 411,400 / 24,001 = 17.14. The number is arithmetically sound
and better controlled than most claims in this repo (shuffled + gate-0 +
leak checks all present). It is also narrower than its headline:

1. **Oracle addressing.** The prompt carries `(entity, relation)` ids; the
   store is indexed by them exactly. The experiment measures the read/copy
   interface, not entity linking from raw text (`FACTS-PER-TOKEN.md:62-63`).
   In real text, finding the entity id is most of the problem.
2. **Copy-init read.** Value embedding tied to the output head, read
   projection = identity, gate starts at 0.5. The random-init ablation
   costs 101,029 tokens — the interface is 4× cheaper because the read path
   was pre-wired. Ratio for random-init: only 4.07× (`summary.json`).
3. **One seed, warmup-sensitive.** 17.1× vs 25.6× across two recipes. Quote
   the range 17–26×, never a point constant.
4. **Tokens ≠ wall-clock.** Store arm runs 7,650 tok/s vs gradient 31,900
   tok/s (4.2× slower per token). At 20k facts the store still wins wall
   time (3.1s vs 12.9s to 50%), but at small corpora it loses both.
5. **One-token values, synthetic entities.** No aliasing, no paraphrase, no
   multi-token decode loop. New-relation accuracy is 0.0% by construction.
6. **Break-even is empirical, not derived.** Measured points: gradient wins
   at 1k facts (8,193 vs 24,001 tokens), store wins at 20k. Linear
   interpolation between the two gradient points (21.2 tok/fact marginal)
   puts break-even near ~1.7k facts — arithmetic from two points, not a
   measurement. The honest statement: break-even ∈ (1k, 20k).

Verdict: **17× is a real interface-cost result at 20k facts with given
keys, not a per-fact law and not a pretrain substitute.** The store replaces
per-fact gradient cost; it does not replace language pretraining
(`FACTS-PER-TOKEN.md:54-56`).

## 2. Primaries (fetched this session; borrow / refuse)

### 2.1 Geva et al., FFN layers are key-value memories [arXiv:2012.14913]

- Each FFN row = key (input pattern) × value (output distribution); upper
  layers hold the semantic patterns, and composition across rows/layers
  produces predictions — a single row rarely decides.
- **Borrow**: the decomposition itself. Gradient FFN is a *learned,
  fuzzy* key-value store; its keys are patterns, not addresses. That is why
  it generalises and why it cannot be written exactly.
- **Refuse**: expecting exact fact recall from it. Composition is the
  feature for language and the bug for facts.

### 2.2 Meng et al. (ROME), factual associations are localised in mid-layer FFN [arXiv:2202.05262]

- Causal tracing localises factual recall to mid-layer MLP blocks at the
  subject position; a rank-one weight edit writes one association with
  specificity + paraphrase generalisation.
- **Borrow**: a rank-one/closed-form edit is a legitimate *write path*
  into gradient FFN for small fact sets, and the causal-trace method is
  how we should localise reads in our own model before wiring the store.
- **Refuse**: sequential ROME-style edits at scale. Interference grows
  with edit count; it is an editor, not a corpus store.

### 2.3 Lample et al., large memory layers with product keys [arXiv:1907.05242]

- Product-key structure gives exact nearest-neighbour search in
  O(√|K|) comparisons over up to ~1B memory slots; only a few slots update
  per input. A 12-layer memory model beat a 24-layer transformer at 2×
  inference speed on 30B words.
- **Borrow**: product keys as the *learned-address* read path, and the
  exact-search property. Local evidence agrees on the failure mode:
  without load balancing, learned routing collapses (87.5 effective rows).
- **Refuse**: training the table by gradient as the fact-write path.
  Facts need assignment, not gradient steps; trained rows are for patterns.

### 2.4 Sukhbaatar et al., augmenting self-attention with persistent memory [arXiv:1907.01470]

- Fixed-size persistent memory slots read/written by attention, shared
  across positions — capacity that does not grow with context.
- **Borrow**: the slot abstraction for *patterns* (always-on bias terms).
- **Refuse**: slots as the fact tier. A fixed slot bank is a bottleneck
  by design; facts need an addressable index whose size follows the corpus.

### 2.5 Wu et al., retrieval heads explain long-context factuality [arXiv:2404.15574]

- <5% of attention heads do in-context retrieval; pruning exactly those
  heads destroys retrieval (hallucination) while pruning others does not;
  tasks answered from intrinsic knowledge are much less affected by
  masking retrieval heads.
- **Borrow**: the division of labour. Keep a few retrieval heads for
  in-context copy (our KeyStore NIAH tier); do not spend parameters on
  many heads to move facts that should live in the store.
- **Refuse**: equating "has retrieval heads" with "knows facts". In-context
  retrieval and parametric recall are different mechanisms with different
  failure modes — local NIAH (5/8 via store) vs fact recall (17×) results
  already show this split.

### 2.6 Borgeaud et al. (RETRO), retrieval from trillions of tokens [arXiv:2112.04426]

- Conditioning on retrieved chunks from a 2T-token database matched
  GPT-3/Jurassic-1 quality with 25× fewer parameters.
- **Borrow**: the economic point — explicit memory buys capacity cheaper
  than parameters. RETRO retrieves *text chunks*; our coded store retrieves
  *values by exact key*, which is cheaper still for tabular facts and
  useless for prose facts. Both belong; neither replaces the other.

## 3. Thesis

**Bold claim: at 200M–3B, facts must live in an exact-address store written
by assignment and read by index — not in attention KV, not in gradient FFN,
and not (yet) in a learned-address table. Gradient training should teach
only the interface: entity linking, read gating, and composition. Attention
keeps a small retrieval-head budget for in-context copy. Learned-address
memory rows are demoted to a pattern tier, trained by gradient, never used
as the write path for facts.**

Three tiers, each with one job:

| Tier | Mechanism | Write | Read | Job |
|---|---|---|---|---|
| T1 facts | `CodedFacts`: exact `(entity, relation)` → value pointer, deduplicated value table | assignment, 0 FLOP | O(1) index + fetch, ~0.001 GFLOP/query class | tabular facts at corpus scale |
| T2 patterns | dense FFN (+ optionally MemoryFFN rows with load balancing) | gradient | matmul | composition, paraphrase, prose knowledge |
| T3 context | few retrieval heads + KeyStore (in-window) | KV / 4-gram keys | attention copy | facts stated in the prompt |

Why T1 and not T2 for facts: a fact is a triple, not a pattern. Coded as
indices it costs relation-bits + pointer-bits per fact (5 B at 1k relations
× 10M values) plus shared codebooks, vs 192 B for one 768-wide 2-bit FFN
row — a ~30× density win from value deduplication alone
(`research/CODED-FACTS.md:17-34`, arithmetic from `coded_facts.py:318-320`).
Why T1 and not learned addressing: learned keys need load balancing to
avoid collapse, miss 31.3% under product keys at 100k facts, and still only
reach 99.93% with 4 candidates where exact addressing is 100% by
construction (`WRITTEN-WEIGHTS.md:137-142`; `FACTS-IN-WEIGHTS.md:15-22`).
Why not attention: KV grows with context and retrieval heads are <5% of
heads doing copy, not storage (Wu et al.).

Honest naming: T1 is an index that ships *with* the weights file and loads
into RAM. Calling it "knowledge in weights" is marketing; the defensible
claim is **quality per megabyte and tokens per fact**, with the store
counted in the file budget.

## 4. Decisive write/read probe (pre-registered)

One experiment decides T1-vs-learned-vs-gradient at production-like scale.
It extends `tools/fact_store_experiment.py`; it does not replace its
controls.

### 4.1 Arms (same seed, data order, LR schedule, token budget accounting)

| Arm | Write path | Read path | Question it answers |
|---|---|---|---|
| A gradient | facts in training text | FFN/attention only | baseline cost per fact |
| B exact store | `CodedFacts.write` by assignment | index read, identity projection | interface cost with given keys |
| C exact + learned link | assignment | read keyed by *linked* entity id from a trained linker on raw text (aliases, surface variants) | does T1 survive removal of oracle ids? |
| D learned rows | MemoryFFN `write_rows` (assignment into rows) | product-key top-4 + load balancing | is learned addressing close enough to exact to matter? |
| E rank-one edit | ROME-style closed-form edit per fact (subsample ≤5k facts) | FFN | small-corpus editor ceiling |

### 4.2 Data

- Synthetic ladder: 1k / 20k / 200k / 1M facts, disjoint
  `(entity, relation)` eval splits, values 1-token **and** 4–8-token
  (multi-token decode is in scope, not deferred).
- Real-text arm: ≥100k Wikidata-style triples rendered as raw sentences;
  entity linking scored separately (linker accuracy reported, not hidden
  inside end accuracy).
- Paraphrase arm: eval queries with unseen surface forms of the entity
  (alias, abbreviation, word-order change) — the arm the 17× result lacks.

### 4.3 Controls (all mandatory, counters armed per repo rule)

1. Shuffled store: accuracy vs true values collapses, match to shuffled
   values ≥95% (proves copy, not parametric recall).
2. Gate/read zeroed: accuracy ≤1% (proves no leakage into weights).
3. Prompt-leak audit: value token present in prompt 0/1000.
4. Missing key / new entity / new relation: read raises or abstains —
   measured abstention rate, never a nearest-match guess.
5. Duplicate key: last-write-wins verified.
6. Counters: `coded_facts_write/read` > 0 or the run is invalid.
7. Load sweep interference: accuracy at each corpus size, not only at 20k.

### 4.4 Metrics and gates

| Metric | Gate |
|---|---|
| Tokens to 50% on held-out facts, arms A–E at each corpus size | B/C beat A by ≥10× at 200k facts; break-even corpus measured, not interpolated |
| Arm C end accuracy with learned linker | within 5 points of arm B (else T1 needs a linker budget line before adoption) |
| Paraphrase arm accuracy | reported per arm; no gate — this is the number that decides whether T1 is storage-only |
| Bytes per fact (entries + amortised codebooks) and file MB | reported from `budget()`, counted in model file |
| FLOP per write / per read; tok/s degradation vs A | read ≤1% of step FLOPs; tok/s hit ≤5% (KeyStore precedent: −2.3%) |
| Wall-clock to 50% (not just tokens) | store arm wins wall-clock at ≥200k facts despite lower tok/s |
| Multi-token value accuracy | ≥90% of 1-token arm accuracy |

Kill criteria: if arm C loses >5 points to B, or paraphrase accuracy is
~0 while arm A/D retain >20%, the thesis narrows to "T1 for tabular facts
with a linker and a fallback to trained FFN" — still shippable, but the
17× headline must be retired. If arm D matches B within 2 points at 1M
facts with ≤5% tok/s cost, learned addressing replaces exact addressing
(soften the thesis accordingly). One seed minimum; two seeds for the
headline ratio (the 17× vs 25.6× spread is the cautionary tale).

## 5. Spec sheet (200M / 1B / 3B)

Sizing formulas from `coded_facts.py:297-325,467-489` (arithmetic computed
for this doc, not measured):

- entry bytes/fact = ⌈(relation_bits + pointer_bits)/8⌉
- entity codebook = entities × dim × 2 bit; relation codebook likewise
- value table = values × max_tokens × value_bits
- offsets = (entities+1) × 4 B

| Tier | Entities | Relations | Values | max_tok | Codebooks+offsets | Entry B/fact | 10M facts entries |
|---|---:|---:|---:|---:|---:|---:|---:|
| 200M | 250k | 512 | 2M | 8 | ≈81 MB | 4 | 40 MB |
| 1B | 1M | 1k | 10M | 8 | ≈356 MB | 5 | 50 MB |
| 3B | 5M | 4k | 50M | 8 | ≈1.78 GB | 5 | 50 MB |

Integration contract:

- Store ships in the checkpoint file; `budget()` bytes count against the
  file-size budget exactly like parameters (`TECHNOLOGIES.md` quality-per-MB
  framing). No hidden disk dependency at inference: if it does not fit RAM,
  it does not ship in that tier (the 10⁹-fact / 67 GB ternary-index wall in
  `WRITTEN-WEIGHTS.md:152-153` is the hard ceiling, not a roadmap item).
- Writes are bulk (`_build` merge), not per-token (`coded_facts.py:336-339`);
  online per-turn writes go through a small delta buffer rebuilt at epoch
  boundaries — do not build a per-token write loop in v1.
- Read is injected at the query position behind a learned gate; gate=0
  ablation stays in CI so "the store is actually read" remains a checked
  invariant, and counters arm on flag (`MissingReport` discipline).
- T2 keeps dense FFN always on; the gate blends, never replaces
  (`HYBRID-MEMORY.md:62-69` shape, but without the per-token memory read
  that cost 1.49× FFN — T1 reads happen at query tokens only).
- T3: cap retrieval-head spend; GQA with few KV heads is sufficient for
  copy. Do not grow heads to store facts.

Explicitly not in v1: the "Shelf" of specialist models
(`WRITTEN-WEIGHTS.md:52-79` — gated on written weights first, still
unverified router accuracy), per-token learned-address reads, and any
claim that T1 improves reasoning. Facts ≠ synthesis
(`CODED-FACTS.md:84-92`).

## 6. What this does not prove

- Entity linking from raw text is unmeasured; arm C is the experiment, and
  until it runs the 17× applies to given keys only.
- Paraphrase/alias generalisation of an exact store is 0% by construction;
  whether production queries are mostly canonical-key lookups is a data
  question, not an architecture one.
- Verified-data quality and fact storage are different levers: the
  verified_value programme died at ≈1× (`VERIFIED-DEAD.md`), which neither
  supports nor refutes T1 — but it forbids claiming "written facts" as a
  data-quality multiplier.
- Scale beyond 20k facts (200k/1M) and multi-token values are probe
  targets, not results. The 1.8×10⁹-fact / 12.3 GB arithmetic in
  `CODED-FACTS.md` is a sizing model, checked only at 10⁶ scale by its own
  stated first measurement — which has not been run.
- Cost accounting must include codebooks and the value table in the file;
  several local notes quote entry bytes alone. Quote totals or do not quote.

## References

Local (this repo, `train/`): `research/FACTS-PER-TOKEN.md`,
`research/KNOWLEDGE-PER-TOKEN-MEASURED.md`, `research/FACTS-IN-WEIGHTS.md`,
`research/CODED-FACTS.md`, `research/WRITTEN-WEIGHTS.md`,
`research/HYBRID-MEMORY.md`, `research/MEMORY-HALF-WORKS.md`,
`research/RETRIEVAL-WORKS.md`, `research/VERIFIED-DEAD.md`,
`research/SHIPPABLE-MECHANISMS.md`, `research/TECHNOLOGIES.md`;
`runs/fact_store/summary.json`; `src/dormouse_train/model/coded_facts.py`,
`memory_ffn.py`, `keystore.py`; `tools/fact_store_experiment.py`,
`tools/fact_store_analyze.py`, `tools/verified_value_bpb.py`,
`tools/verified_value_reason.py`.

Primaries fetched this session (arXiv abstract/full text):

- Geva, Schuster, Berant, Levy. Transformer Feed-Forward Layers Are
  Key-Value Memories. arXiv:2012.14913.
- Meng, Bau, Andonian, Belinkov. Locating and Editing Factual Associations
  in GPT (ROME). arXiv:2202.05262.
- Lample, Sablayrolles, Ranzato, Denoyer, Jégou. Large Memory Layers with
  Product Keys. arXiv:1907.05242.
- Sukhbaatar et al. Augmenting Self-Attention with Persistent Memory.
  arXiv:1907.01470 (as cited in Geva et al.).
- Wu, Wang, Xiao, Peng, Fu. Retrieval Head Mechanistically Explains
  Long-Context Factuality. arXiv:2404.15574.
- Borgeaud et al. Improving Language Models by Retrieving from Trillions
  of Tokens (RETRO). arXiv:2112.04426.

## 7. Arm C subset probe (measured 2026-12-13, `tools/memory_link_probe.py`)

No linker existed in the repo (grep: `src/` + `tools/`), so the probe fits
the smallest honest one in the probe file only: IDF-weighted char 3-5gram +
word + initial features, one centroid per entity fitted on its canonical +
word-order surfaces, cosine argmax. A gradient-trained dual encoder is the
upgrade path, not measured here. Store: the real `CodedFacts`
(`src/dormouse_train/model/coded_facts.py:284`), dim=32, 1-token values,
16 relations, 10 facts/entity, relation ids oracle (entity linking isolated).
Entities share first/last tokens (seeded syllable pools); eval variants:
canonical and reversed (seen types), middle-initial, abbreviation
(`F. Last`), 1-char typo (unseen = spec §4.2 paraphrase arm). CPU, 4 threads,
94 s wall for the full ladder + controls (1M-fact point: 58 s).

| Facts (entities) | canonical | reversed | middle | abbrev | typo | paraphrase mean | oracle end |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1k (100) | 1.000 | 1.000 | 1.000 | 0.290 | 1.000 | 0.763 | 1.000 |
| 20k (2k) | 1.000 | 1.000 | 1.000 | 0.175 | 0.998 | 0.724 | 1.000 |
| 200k (20k) | 1.000 | 1.000 | 1.000 | 0.074 | 0.995 | 0.690 | 1.000 |
| 1M (100k) | 1.000 | 1.000 | 1.000 | 0.041 | 0.993 | 0.678 | 1.000 |

Link accuracy = end accuracy at every point (read is exact given the right
entity; a wrong entity holding the relation returns a wrong value, a wrong
entity missing it abstains). Eval n=100-2,000 per variant. Abbreviation
collapse is an information ceiling, not linker capacity: `F. Last` is shared
by ~21 entities at 100k in this pool (1/21 ≈ 0.048 ≈ measured 0.041); no
linker can beat it without more context. Budget at 1M facts (dim=32):
`budget()` total 3,612,484 B = 3.6 B/fact (entries 2 B/fact).

Controls (spec §4.3, at 1M facts): shuffled store acc-vs-true 0.0005,
match-to-shuffled 1.000; gate=0 analogue (no-read constant; this probe has
no transformer gate) 0.000; prompt leak 0/2000; missing-relation read raises
2000/2000 (abstention at store level); duplicate key last-write-wins true;
counters `coded_facts_write`=1,000,000, `coded_facts_read`=11,280 (>0);
novel entities: forced guess wrong 500/500 by construction, mean best
cosine 0.226 vs typo-in-registry 0.731 (a ~0.4 threshold would abstain;
not implemented, flagged).

Break-even (arm A/B token costs CITED from `FACTS-PER-TOKEN.md` warmup-10,
not re-measured; arm-A two-point line 8,193@1k→411,400@20k extrapolated;
store curve linear between CITED 50%@24,001 tok and 100%@199,920 tok —
crude): oracle/canonical p=1.0 → 1,745 facts (matches §1.6 ~1.7k);
paraphrase mix p=0.678 (1M-fact p applied at all N) → 5,682 facts,
ratio at 200k extrapolated 39× (oracle 176×); abbreviation-only p=0.041
→ no break-even (p≤0.5 ceiling). Gate §4.4: arm C within 5 pts of B —
PASS for canonical/reversed/middle/typo surfaces at every ladder point,
FAIL for abbreviation-bearing mix (67.8% vs 100%); per §4.4 kill criteria
the thesis narrows to "T1 + linker + abstain/fallback where the surface
drops identifying information". Multi-token-value gate: NOT RUN (1-token
values). tok/s and wall-clock-vs-A gates: NOT MEASURED (no transformer).

Next step (full arm C): gradient-trained dual-encoder linker inside the
`fact_store_experiment.py` harness + real-text arm (§4.2, ≥100k Wikidata
triples — data pipeline dominates). CITED harness cost: the whole 17× sweep
was 0.10 GPU-h; budget 0.1-0.5 GPU-h per ladder point for the synthetic
arms, real-text arm uncosted until the corpus exists.

## 8. Arm C gradient linker (measured 2026-12-13, `memory_link_probe.py --arm-c`)

Gradient dual-encoder vs the §7 IDF centroid at the 200k-fact point
(20,000 entities; same generator/store, `CodedFacts` read-only). Encoder:
hashed char-ngram EmbeddingBag (8192 buckets, dim 128) → LayerNorm → MLP
(128→256→128) → L2-normalized surface embedding; entity side is a learned
20,000×128 embedding table; full-softmax cross-entropy (logit scale 10).
3,674,752 params. Training: 5 surfaces/entity (canonical, reversed, middle,
2 typo augmentations; abbreviation NOT trained), 100,000 samples, 14 epochs,
batch 512, 2,744 steps, AdamW lr 3e-3. CPU only (4 threads; both GPUs had
other tenants at launch), train wall 1,002 s, total 1,016 s. Val link
accuracy (fresh typo+canonical): 0.9997.

| Variant (n=2,000) | gradient C | IDF §7 | Δ |
|---|---:|---:|---:|
| canonical | 1.000 | 1.000 | 0.000 |
| reversed | 1.000 | 1.000 | 0.000 |
| middle | 1.000 | 1.000 | 0.000 |
| abbreviation | 0.012 | 0.074 | −0.062 |
| typo | 1.000 (0.9995) | 0.995 | +0.005 |
| paraphrase mean (unseen 3) | 0.670 | 0.690 | −0.020 |

Link = end accuracy again (oracle end 1.000). Gate §4.4 "arm C within 5
points of B": PASS canonical/reversed/middle/typo, FAIL abbreviation — same
verdict pattern as IDF. Gradient training bought typo robustness (+0.5 pt)
and lost 6.2 pts on abbreviation (learned tie-breaking inside the
`F. Last` group is worse than the centroid's; the ceiling is unchanged).
Verdict: ≤ IDF on paraphrase at this scale → no gain; the IDF centroid
linker is the keeper, gradient dual-encoder not justified by this probe
(at 45 min CPU for one load point vs seconds to fit centroids).

Abstention (best-cosine threshold tuned on val = known typo/canonical +
novel canonical surfaces, objective known-accept + novel-abstain):
τ=0.6962 gives perfect val separation — known accept rate 1.000,
accuracy-on-accepted 0.9995, novel abstain 1.000 (val 1,000 and a fresh
500/500, vs the §7 score-blind forced guess wrong 500/500). Applied to
eval: canonical/reversed/middle/typo accept rate 1.000; abbreviation
accept rate 0.095 with acc-on-accepted 0.011 (accepted abbreviations are
confidently wrong tie members — abstention converts most abbrev errors to
abstentions but cannot fix the accepted tail).

Controls subset at 200k: shuffled store (oracle-linked read of permuted
pointers) acc-vs-true 0.0005 (cf. §7 0.0005 @1M); gate=0 analogue
(no-read constant) 0.000. Break-even update (CITED arm-A line, unchanged
method): paraphrase p=0.670 → 5,822 facts (was 5,682 at-IDF-p; 38× at 200k
extrapolated); abbreviation p=0.012 → still no break-even. No change to
§7 conclusions.

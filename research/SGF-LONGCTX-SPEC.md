# SGF (arXiv:2612.17084) as a KV replacement in our stack: mechanism, wall analysis, decisive test

Date: 2026-12-15. Design only: no code, no training, no GPU run, no commit.
Labels: **PAPER** = arXiv:2612.17084v1 (Curtis Siemens, SemGrav Inc., 10 Dec 2026,
27pp) as read in full text. **MEASURED** = repo anchor (`file:line`). **DESIGN** =
unmeasured proposal here, never a result. **arithmetic** = computed from stated inputs.

Companion docs: `INFINITE-CONTEXT-LSA-MSA2.md` (LSA+MSA2 line, CLOSED, sections 9-12),
`RESEARCH50-longctx-curriculum.md` (gates), `GQA-SHARP.md`, `CONTEXT-CSA-HCA.md`.

## 0. Verdict

**DESIGN: SGF does not evade our three measured walls; it relocates them, and the paper's
own evidence shows where.** The field tier replaces *selection* with *merging* (every
token absorbed, similar wells averaged), so the index-quality wall becomes merge-cost
quality — which the paper does not disclose. Exact-detail recall (needles, values, dates)
is carried mainly by the second tier, orbital recall: a text store on disk selected by an
untrained lexical+attention heuristic and rehydrated as KV. That is a retrieval index by
another name, tuned on RULER during development (PAPER §10). On our measured geometry the
field-only tier is exactly the plug-in compression path that already failed once
(mean-pool HCA relerr 0.69-0.92, MEASURED). The one cheap test that separates "field
carries it" from "text store carries it" is a single-layer L11 replay with field-only vs
oracle-recall arms and deleted-needle controls (§5). Until that passes, do not adopt.

Paper headline numbers (all **PAPER**, self-reported, §5-6): Gemma 4 E2B (~2B eff.,
trained 128K), resident state ~19 MB flat 4K→4M; RULER SGF 87.1 vs full-KV 72.5 @128K,
86.3 @1M, 80.7 @2M, 82.4 @4M (full KV would be 25.8 GB); equal-memory streaming cache
10.6 @128K; two 20k-turn conversations (8.4M/9.2M tokens) flat memory/speed/failure rate;
deep4y 2M tokens, 71% thinking-on on 424 passing-fact questions, right value recalled for
333/424 either way.

## 1. SGF mechanism in mechanical terms (PAPER, §3)

SGF is a cache-layer replacement at inference time, two tiers, no trained weights, no
external embedding model/index, nothing pasted into the prompt (PAPER §3, §1).

### 1.1 The field (§3.1)

Per field-serving layer, per KV head, the model attends at every step over one read laid
out as:

```
[anchor][gist wells][recalled pool][bridge][window][current token]
```

- **Anchor:** leading block (normally the system prompt), held exact, never merged or
  evicted.
- **Gist field:** a fixed maximum number of *wells* per KV head (count undisclosed).
  A well stores a key centroid `κ`, a value centroid `ν`, a mass `M`, a representative
  position `p` on the true token axis, plus bookkeeping (read attention, topic codes).
- **Bridge:** a small batch of tokens that left the window, still attended exactly,
  awaiting absorption.
- **Window:** most recent tokens, exact.
- **Recalled pool:** entries orbital recall brings back for the current turn only (§1.3).

Every tier has a fixed upper size, so read shape and resident bytes are length-invariant.

**Position-free storage.** Keys are stored *pre-RoPE* (`k_pre`). De-rotation is the exact
orthogonal inverse of the model's own rotation (`k_pre = k_post·cos(t) − rot(k_post)·sin(t)`,
rotate-half convention, PAPER §3.1). All merging happens on `k_pre`; rotation to the read
position happens at read time. Merging post-RoPE keys would mix phases from different
positions — this is the one fully specified, checkable piece of the design.

**Absorption.** When the bridge fills, its batch is absorbed: attention-sink tokens
(punctuation, chat-template markup, specials — set undisclosed) are filtered; every other
token becomes a new well with its own exact de-rotated key and exact value, `M=1`,
`p`=true position. Below budget nothing is merged: the field is lossless up to budget.
Overflow is absorbed chunk-by-chunk during a long input, before the next chunk is read;
a new turn is fed as a delta, earlier context never re-encoded.

**Merging.** Over budget, pairs merge until back at budget. Ordinary merge is
mass-weighted averaging on all of `κ, ν, p`:

```
M' = Mi + Mj,  κ' = (Mi·κi + Mj·κj)/M',  ν' = (Mi·νi + Mj·νj)/M',  p' = (Mi·pi + Mj·pj)/M'
```

The pair chosen has the **lowest merge cost**, whose main term is distance between the
two pre-RoPE key centroids (redundant content merges first, distinctive wells survive).
Further undisclosed terms: protect wells the model is actively reading; merge heavy
wells last (anti-runaway-centroid); keep different topics apart (online topic codebook
built from the model's own keys). Each gist well's logit gets an additive bias **growing
with its mass** (form undisclosed). Maintenance extras (PAPER §3.1): no recency eviction;
stale wells may be *replaced* by a fresh token; wells near current focus protected, stale
topics coarsen first; a merge that would blur a sharp young well with a blurred old one
keeps the young well's content instead; a well monopolizing a head's attention is released.

### 1.2 The read-position frame (§3.2)

No position the model sees ever exceeds its trained range. All reads are mapped into a
fixed frame `[0, A+S]` (A = anchor length, S = frame span). On Gemma 4 E2B the model reads
positions 0..1,071 at 4K and at 4M alike (trained range 131,072). Layout past identity
range: anchor at `0..A-1`; gist wells in a band `g_far=A .. g_near=A+S-W-B-1`; bridge and
window contiguous behind the query; query pinned at `A+S`. Window geometry relative to
the query is depth-invariant.

Well frame position from age: `a = max(L-p, W+B)` (L true length, p representative
position), normalized `u = clamp((a-(W+B))/D, 0, 1)` with
`D = max(L-p_oldest-W-B, 1)`, frame pos `g_near - u·(g_near-g_far)` — older wells farther.
A minimum-gap pass then spreads wells: gap `= min(1, (g_near-g_far)/max(n-1,1))`, rank-clamp
plus one upward pass, so consecutive wells are ≥1 gap apart in age order and the band is
never exceeded. Gist keys are re-rotated to frame positions whenever the frame moves
(absorption/merge/new turn); window/bridge keys move by one composed rotation
`R(x_frame - x_stored)` (rotary rotations compose; in their llama.cpp build this runs
inside the decode graph). All maintenance uses true token age; only presented positions
are bounded.

### 1.3 Orbital memory + recall (§3.3-3.5)

The field cannot keep every exact detail at fixed size, so beside it the same layer:

- **Writes (§3.3):** after each user turn is fed, the turn is split into statement units;
  a unit is written only if it passes a gate set (undisclosed), one gate being the model's
  own surprisal as it read the unit. Record = statement text + true position + exact
  user-turn text at that position + preceding-text span + day told. An update to the same
  fact overwrites the value and keeps the old as a linked retired copy. Records live under
  RAM+disk budgets; idle records page to disk (small RAM index kept), and anything a turn
  could select is brought back before selection, so paging cannot change the candidate set.
  Stored as **text, not KV**: median 7.3 MB on disk @1M-4M, max 52.4 MB @4M (PAPER Table 3).
- **Selects (§3.4):** recall runs on the incoming user text *before* it is fed. Follow-ups
  to the previous answer recall nothing unless they ask to be reminded; records still in
  the exact window are skipped. Candidates share content words with the prompt; selection
  combines word rarity in the store, the model's own prompt→candidate attention, record
  links, time told, and update history. Scoring undisclosed.
- **Rehydrates (§3.4):** selected records re-enter as **keys/values, not text**. A second
  llama.cpp context on the same weights re-prefills `[system][original preceding text]
  [record in its user-turn markup]` from position 0; only the record's own KVs are kept.
  In field layers they are rotated into the frame and placed close behind bridge/window
  ("reads as recent but behind the live window"), in the recalled pool for this turn only,
  removed at the next turn. Nothing is added to prompt or system prompt.
- **Long inputs (§3.5):** body/tail split. Body fed in chunks, absorbed as it goes,
  statement units written to a per-document store; recall then runs on the tail (the
  question), tail fed last. Whole-text questions (most-frequent words) draw on a summary
  frequency record written at end of reading — admittedly approximate (§10).

One turn in outline (PAPER §3.6): clear pool → (long: feed body, write units) → unpage
candidates → select on text → rehydrate → place in pool → feed text → write gated units →
generate over `[anchor][gist][recalled][bridge][window]`; tokens leaving window → bridge
→ absorb; merge any layer over budget.

**Deployment shape (PAPER §3.1, §4):** Gemma 4 E2B has 35 layers, 15 holding KV, of which
3 global + 12 sliding-window. **SGF serves only the 3 global layers**; sliding layers keep
their exact recent ring under their own mask (512); shared-KV layers need no state. So
"19 MB flat" bounds only the part of the cache that would grow. Runner: Q8_0 GGUF +
llama.cpp, RTX 5070 Ti 16 GB. Speed (PAPER §5, §10): prefill 720-1,000 tok/s vs full-KV
25,000→5,000; decode 51-53 tok/s flat vs full-KV 190 (4K) → 131 (128K); ~7 ms/token of
their own per-token work, much of it CPU between GPU steps. **SGF is slower wherever full
KV fits** — the saving is memory and reach, not speed.

### 1.4 What it would mean in our stack (DESIGN)

Our stack (MEASURED): `[kda,kda,attn]` tiled, 191M shape 12 layers (8 KDA + 4 GQA), d768,
12 Q heads, 2 KV heads, head_dim 64; KDA fixed state 1.5 MiB total independent of T;
GQA KV 2,048 B/token bf16 (`INFINITE-CONTEXT-LSA-MSA2.md:38-51`,
`RESEARCH50-longctx-curriculum.md:47-59`). Trained RoPE range 0..4095; the current 8,192
window is already a 2× extrapolation, needle-gated (`RESEARCH50-longctx-curriculum.md:57`).

Mapping, per GQA layer only (KDA has no KV cache to replace; it stays the always-on gist,
as in the closed LSA+MSA2 design, `INFINITE-CONTEXT-LSA-MSA2.md:78-83`):

| SGF tier | our-stack instantiation (DESIGN) |
|---|---|
| anchor | system prompt + first-turn tokens, exact, never merged |
| window | exact GQA ring — **but see frame constraint below** |
| bridge | tokens leaving the window, exact, absorbed in 64-token batches (our KDA chunk) |
| gist wells | merged pre-RoPE `κ`, mass-weighted `ν`, `M`, true `p`; budget per KV head |
| recalled pool | rehydrated record KVs, current turn/chunk only, behind window |

**Frame constraint bites here.** The frame must contain anchor+gist band+recalled+bridge+
window+query contiguously, query pinned at the end. Paper's total frame is 1,072 slots
because their window tier is small. Our trained range is 4,096 positions (MEASURED
`RESEARCH50-longctx-curriculum.md:57`): keeping W=8,192 exact puts frame positions to
~9,728+, i.e. the current 2× extrapolation *plus* gist-band spread, untested. Taking the
frame literally forces **W ≤ ~2,048** (DESIGN default: anchor ≤256, gist band ≤1,024
positions, recalled ≤512, bridge 256, window 2,048 ⇒ frame ≤4,096, inside trained range).
That trades away the exact 8,192 window the exp1-4 harness relied on (E0 arm). This is a
real architectural cost of the SGF shape in our stack, not a free replacement: either
(a) shrink the exact window and let gist+recall carry 2k-8k range too, or (b) keep
W=8,192 and accept extrapolated frame positions as a named confound. §5 tests (a) as
primary, (b) as reference arm.

Per-layer resident bytes at DESIGN defaults (arithmetic): wells 512/KV-head budget is a
*slot* count; bytes = layers(4) × KVheads(2) × wells(512) × (κ+ν: 2×64×2B bf16) +
mass/pos/bookkeeping. At 512 wells/head: 4×2×512×256B ≈ 1.0 MB for centroids, plus the
exact window 2,048 tok × 2,048 B/tok = 4.2 MB (at W=8,192: 16.8 MB total across GQA
layers, MEASURED ring 16 MiB, `RESEARCH50-longctx-curriculum.md:54`).
Either way far under the 2 GB gate; the gate that can actually fail is wall, not bytes.

## 2. Does training-free SGF evade our measured walls, or move them?

Our walls, all MEASURED on captured L11 q/k/v (exp1-4 harness, `runs/sft_posttrain_full_r2`,
262k capture, 20 episodes/span):

- **W1 index quality is the lever.** Exact descent and distilled indexer both hit needle
  20/20 @32k-256k with output relerr 0.6-2.7% reading 4.7% of past @256k, but E2 (distilled)
  gave **no gain over E1** (fixed orthonormal projections): "index quality — not search or
  block budget — is the lever; N-LSA native training is the next gate"
  (`INFINITE-CONTEXT-LSA-MSA2.md:413-422, 555-558`). Plug-in selectors on dense ckpts failed
  outright: block selection 0/4 layers non-oracle, HCA mean-pool and zero-shot CSA indexer
  relerr 0.69-0.92 (`INFINITE-CONTEXT-LSA-MSA2.md:20-27`).
- **W2 0% pruning.** Cauchy-Schwarz radius bound prunes **0.0%** of nodes (three bound
  variants + whitening); beam search "prunes" only by becoming non-discriminative —
  needle-deleted control fires 20/20 (`INFINITE-CONTEXT-LSA-MSA2.md:418-420, 603-610, 653-657`).
  Verdict CLOSE for search tweaks (`:668-672`).
- **W3 mass ceiling.** Captured mass saturates at **0.838** @256k (m=64; m 32→64 buys +0.007);
  needle always in top-32 (share 0.88-0.89) but the remaining probability sits in blocks the
  index scores low (`:688-693`). Verdict CLOSE: "Index quality is the lever" (`:697`).
- Supporting MEASURED facts: KDA carries a needle across one seam **0/40** (`:45`);
  GQA diffuse beyond window on L2/5/8 (top-64 mass 0.46-0.62 @131k), sharp only at L11
  (`:46-48`); IVF recall@1 1.000 @3.79% scan but **6.3× slower** than exact GEMM (`:51`);
  cadence wall fine (1.01-1.05× @64-token cadence) but per-query 3.6-5.5× (`:617-621`).

### 2.1 Against W1 (index quality): moved, twice

SGF has no selector over blocks, so the LSA index-quality wall does not apply to the
field — instead the analogous quality is **merge-cost quality**: which pairs to average
determines whether a distinctive token survives as a sharp well or dilutes into a
centroid. The paper's main term (pre-RoPE key distance) is the natural choice and is
disclosed; the protective terms (read-protection, heavy-last, topic separation,
young-well preservation, monopolizer release, stale replacement) are *not* disclosed
(PAPER §1 Scope, §11). Those terms are exactly where a tuned-on-RULER heuristic can hide
the same overfitting our distilled indexer showed (no gain over untrained projections).
And the exact-detail path — orbital recall — **is** an index: content-word overlap + IDF
rarity + prompt attention + recency + update history, untrained, heuristics tuned during
development on RULER <128K and on deep4y's year1 suite (PAPER §8, §10: 2028-2030 "not
strictly held out", two fixes followed the first run on them). Lexical overlap is weaker
than our failed mean-pool/IVF selectors on diffuse layers in one respect: it cannot rank
what shares no words with the query. PAPER §9 confirms the predicted failure shape:
multi-query misses are each "one value out of four ... not among the recalled material;
orbital recall brought back three of the four needles. These misses are SGF's, not the
model's." That is W1 wearing a text-store costume.

### 2.2 Against W2 (0% pruning): dissolved, at a price we measured in another form

No tree, no bound, no search: SGF pays **absorption+merge on every token** instead of
search per query. The 0.0%-prune fact (descent = linear scan) is avoided by not searching.
But the cost lands where IVF's 6.3× GEMM penalty landed: per-token work that does not
vectorize into our existing GEMM path. Paper's own numbers (PAPER §10): ~7 ms/token CPU
SGF work, decode 51-53 vs 131-190 tok/s full-KV, prefill ~800 vs 5,000-25,000 tok/s.
Our cadence gate (≤1.5× exact-window @64-token cadence, MEASURED 1.03× for the tree
descent) is the wrong-shaped gate for SGF: absorption is per-token, not per-cadence.
The honest gate is per-token wall vs exact-window decode (§5), and on paper's numbers
their implementation would fail it by ~3×. Whether merge work can be batched at bridge
granularity (absorb 64 at once) to pass is DESIGN, unmeasured.

### 2.3 Against W3 (mass ceiling 0.838): evaded by definition, replaced by representation error

With wells representing *all* absorbed history, captured mass is 1.0 by construction —
the 0.838 ceiling was a property of top-m *selection*. The error reappears as
**representation error**: merged `ν̄` vs per-token `v`, merged `κ̄` vs per-token `k`.
Our W3 decomposition already named this term: selection error bounded by `(1-M)`, plus
representation error `Σ w_b(s_b - v̄_b)` unmeasured for GQA values
(`INFINITE-CONTEXT-LSA-MSA2.md:184-187`). Plug-in mean-pool compression — the closest
measured analog of mass-weighted centroid merging on a dense checkpoint — failed at
relerr 0.69-0.92 (MEASURED, `:49`). SGF's defense is threefold and each part is testable:
(i) merge only pre-RoPE-similar keys, so `κ̄` is attended almost as members were;
(ii) mass logit bias compensates multiplicity; (iii) exact details bypass the field via
orbital recall. Note (iii) means the paper's needle numbers (100 on single/multi-key at
every length to 4M, PAPER Table 4/§6) **do not isolate the field**: §3.5 runs recall on
the tail for long inputs, and §9 attributes needle-task success to delivered recalled
material. Field-only evidence in the paper is thinner: §7 depth runs (coherence
hand-checks, no needle) and §8's trace that 12 distinct questions were answered from
field-held values up to ~240k tokens back (PAPER §8; supplementary S5 not in our hands).
So on W3: the ceiling is not beaten, it is *renamed* representation error, and the
exactness is outsourced to a text store. §5's field-only vs oracle-recall arms exist
precisely to split this.

### 2.4 The exact failures SGF must survive (pre-registered controls)

Same controls that closed the LSA line, applied to wells/recall instead of blocks:

1. **Deleted-needle:** remove the needle tokens from the stream (and from the orbital
   store) before absorption. Needle-well attention mass / correct answer must collapse to
   ≤1/20. If it stays ≥18/20, the arm is reading the answer from somewhere else
   (vacuous, cf. beam b=4 deleted-control 20/20, MEASURED `:657`) — immediate kill.
2. **Shuffled-query / shuffled-position:** query taken from another position (our exp1-4
   definition, `:581-582`) must not retrieve the needle (≤2/20). For orbital recall this
   is the lexical-overlap control: a prompt sharing words but not asking the fact must
   not manufacture the answer.
3. **Recall-ablation (the SGF-specific one):** field-only vs field+recall. If field-only
   fails needle but recall passes, the claim "fixed field represents the whole history"
   is false in the strong sense; SGF reduces to text-store RAG with KV rehydration —
   which may still be useful, but must then be judged against RAG baselines the paper
   refuses (§4: no RAG arm, argued as different system) and against our own IVF/KeyStore
   numbers, not against full KV.
4. **Causality bit-identity** (§3 below) — beam/tree passed this; merging has more
   stateful places to leak the future (frame recomputation, topic codebook, read-counts).

## 3. Formalizable invariants + external verifier (DESIGN)

For our reconstruction (paper's undisclosed terms cannot be invariant-checked; §5 pins
DESIGN substitutes and says so):

- **I1 budget:** for all t, per layer/head: `|anchor|+|wells|+|recalled|+|bridge|+|window| ≤ B_slots`; `|wells| ≤ B_wells`. No tier grows with T.
- **I2 pre-RoPE merge only:** every merge operates on `k_pre`; de-rotation is exact inverse (offline tol: re-rotation maxdiff 0.0 as measured in exp1 harness, `:526`). Post-RoPE keys are never averaged.
- **I3 frame:** every presented position ∈ `[0, A+S]`; query pinned at `A+S`; window/bridge/query relative geometry identical at all depths; wells ordered by age with ≥gap spacing after the min-gap pass.
- **I4 mass conservation:** `Σ_i M_i` = #absorbed non-sink tokens; merge preserves `M'=Mi+Mj`, `κ',ν',p'` mass-weighted; sink filter is a fixed, logged token-id set (no silent drops).
- **I5 causality:** absorption, merge, frame, codebook, and recall-selection decisions at t depend only on tokens ≤ t and (for recall) the current prompt; recalled records satisfy `record_end ≤ t` and are not records from the still-exact window (PAPER §3.4 rule). Pool cleared at turn/chunk boundary.
- **I6 flat resident accounting:** resident bytes = Σ tiers × bytes/slot + codebook + RAM index entries for paged records; formula bytes must equal allocator peak within tolerance at every span, and must be span-invariant (±1% after warmup). Orbital disk bytes reported separately, never folded in (PAPER Table 3 convention); total storage growth reported alongside.
- **I7 determinism:** merge pair choice total order (cost, p_i, p_j, ids); same input ⇒ same wells, same frame, same output bit-identical across thread counts.
- **I8 rehydration provenance:** recalled KV built by re-prefill with `[system][original preceding text][record]`; only record-span KVs enter the pool; placement behind bridge/window in frame; removed next turn.

**External verifier sketch** (numpy/CPU oracle, independent of the torch replay impl,
in the style of `INFINITE-CONTEXT-LSA-MSA2.md:464-476` §6.3):

1. **Frame/rotation oracle:** random keys/positions; assert de-rotate∘rotate = identity to
   tol; assert composed window rotation `R(x_frame-x_stored)` equals direct rotation;
   assert min-gap pass output respects band + ordering on random age sets.
2. **Merge oracle:** brute-force lowest-cost pair on small well sets vs impl; assert
   mass-weighted formulas and I4 conservation after random absorb/merge sequences.
3. **Causality bit-identity:** flip every token after t; assert wells, frame positions,
   pool contents, selection, and layer output at ≤t are bit-identical (exp1-4 passed this
   for tree/beam, `:545, :665`).
4. **Deleted-needle:** ≤1/20 needle-mass hits with needle removed from stream+store.
   **Shuffled-position:** ≤2/20.
5. **Flat-memory audit:** slot counts × bytes at 32k/64k/128k/256k from the *actual*
   replay state (not the config), plus disk-store bytes from the text records written.
6. **Exhaustive-attention oracle:** full causal softmax over the captured 256k q/k/v
   (our exp2 reference) for relerr/mass gates; SGF arm must not read it.

## 4. Provenance caveats (PAPER §1, §10, §11 unless noted)

- **Single author, vendor, patent pending.** Curtis Siemens, SemGrav Inc. Sole author;
  method patent pending; **no code released** — §3 gives data structures, position map,
  merge/position arithmetic, but *not* the full merge-cost function, orbital-write gates,
  recall scoring, or most configuration values (well budget, frame span components,
  bridge/window sizes, mass-bias form). Reference package at semgrav.ai: plans, input
  hashes, outputs, scores, logs, deep4y key/scorer, supplementary S1-S6 — but *not* SGF
  code, memory files, recall/event logs, or internal metrics. Third-party inputs run on
  request "as hardware allows"; NDA self-evaluation invited, independent lab evaluation
  planned — **none reported**. Every number is the author's own run, one desktop
  (RTX 5070 Ti, Q8_0 GGUF, llama.cpp fork).
- **Model-specific shape.** Results ride on Gemma 4's unusual layout: only 3 of 35 layers
  are global-attention and field-served; 12 sliding layers keep exact rings; 20 share KV.
  The 19 MB figure is for that layout (6.3 KB/token full-KV is among the lightest in use,
  PAPER §1). Llama-3.2-1B depth run: 32 MB resident (16 layers × 8 KV heads). No result
  on a GQA hybrid like ours, nothing >2B, no natural-document benchmark (LongBench v2,
  LongMemEval, LoCoMo explicitly not run, §10).
- **RULER self-reported, small-n at depth.** 5 samples/task/length (65 total) except a
  20/task set at 8K/32K (195 unseen there). Beyond-trained-context slopes rest on n=65/
  length; task scores swing 16-32 pts between neighboring lengths (PAPER §6). Development
  used RULER <128K (config then frozen; but recall rules + deep4y memory rules were
  developed against year1/RULER, and two general fixes followed the first deep4y run on
  2028-2030 — "not strictly held out", §8). Full-KV baseline checked against Google's
  published E2B figures (82.2/72.5 vs 83.0/70.4 @32K/128K) — the one external anchor.
  Scoring artifact noted: full-KV under-credited +1.5 pts @16K/64K/128K (PAPER §4).
- **No ablations, no merging baseline.** No component ablations (field vs recall never
  isolated on RULER, §10); no comparison to equal-memory merging/compaction caches
  (InfiniPot, LaCache, AsymKV, KVSlimmer named as the missing baseline); no RAG arm
  (argued different system, §4). Comparisons are full-KV (upper bound that cannot run
  past 128K) and a hand-rolled sinks+recent streaming cache at equal memory (10.6 @128K —
  a weak baseline; its needle scores are 0 by construction).
- **Admitted limits (PAPER §10, §1):** exact whole-text counting approximate at fixed
  size (full-KV leads frequent-words at every length); does not correct model's own
  mistakes; most deep4y/RULER residual misses attributed to model use of recalled
  material (unverifiable without code/logs); paging path exercised only >512K.
- **Speed regression is first-order.** Prefill ~800 tok/s, decode ~52 tok/s flat —
  40-95 min per 2M-4M sample (PAPER §6, §10). Any adoption case must price this.

## 5. One cheapest decisive experiment (DESIGN)

**Level: single GQA layer L11 replay on the exp1-4 captured q/k/v** — not decode-level.
Rationale: the paper's load-bearing claim is that the *field* represents whole history at
fixed size; orbital recall is textbook retrieval-with-rehydration whose cost/quality can
only be judged end-to-end later. If the field tier fails at layer level with oracle recall
available as upper bound, no decode-level run can rescue the field claim; if field+oracle
gap is large, that gap *is* the measured size of the moved wall, and only then is a
decode-level text-store test justified. One layer, CPU/GPU replay over existing capture:
cheapest falsifier on the shelf (exp1-4 protocol, `INFINITE-CONTEXT-LSA-MSA2.md:391-411`).

**Material (MEASURED, reusable):** L11 of `runs/sft_posttrain_full_r2/ckpt.pt` over
262,144 tokens of `data-pretrain-bound/train.bin@200000000`, captured q/k/v + true
positions through `GQA._project` hook (re-rotation maxdiff 0.0); 20 needle episodes/span,
needle = unit direction at cosine 0.9 scaled to median block-mean key norm at depth 0.5
(recorded deviation, `:574-577`); index/window geometry B=64, m=32. If token ids were not
persisted with the capture, re-capture the same slice once (same offset/seed) — do not
change needle construction mid-line.

**Arms** (all at spans 32k, 64k, 128k, 256k; needle query per episode):

| arm | definition |
|---|---|
| E0 exact-window | last 8,192 tokens exact GQA (status quo; MEASURED relerr 21.9% @256k, needle 0/20) |
| E0w exact-window-small | last 2,048 exact (frame-fair control for SGF window) |
| SGF-field | anchor 256 exact + window 2,048 exact + bridge 256 (absorb batches of 64) + gist wells budget 512/KV-head, merges per §1.1 main term only; frame per §1.2 capped ≤4,096 positions; mass bias `log(1+M)` (DESIGN pin, paper form undisclosed); no topic/read-protection/stale-replace in v1 (undisclosed paper extras — failure indicts the published skeleton, not the tuned system; say so in the report) |
| SGF+oracle-recall | SGF-field + recalled pool (≤512 slots) holding the episode's exact needle-block k/v (captured, de-rotated/re-rotated per frame), placed behind window — upper bound of the recall tier with zero selection error |

Sink filter v1: none (recorded deviation; token-id special set to be pinned from the
checkpoint tokenizer before the run if available, else no-filter and note it).

**Metrics per span:** (i) needle hit: renormalized SGF attention weight on needle-containing
wells (provenance tracked in replay) ≥0.5 at the needle query, else miss — plus, for
E0/oracle arms, needle block in attended set; (ii) captured needle mass: SGF weight on
needle wells (field) / true-p mass of attended set (E0, oracle); (iii) output relerr vs
exhaustive full attention over the captured past (exp2 oracle); (iv) wall: per-token
absorb+merge+read time and @64-token bridge cadence vs E0, same device (exp1-4 wall was
CPU 4-thread, `:528` — keep device fixed across arms this time); (v) resident bytes from
actual slot counts (I6 formula + allocator peak), ≤2 GB gate is expected-trivial at one
layer — report the 4-layer extrapolation arithmetic, label it arithmetic.

**Pre-registered gates @256k (pass = all):** needle ≥18/20 (SGF-field; oracle reported
separately); captured needle mass ≥0.95 (field arm, needle-well share definition above —
note this is stricter than exp2's block-mass reading that failed at 0.909); output relerr
≤5% (exp2 E1/E2 achieved 2.5-2.7% by *selecting exact blocks* — SGF must match with
*merged centroids*); wall ≤1.5× E0 at bridge cadence **and** per-token absorb cost
reported (kill if per-token >1.5× E0 per-token — no cadence hiding, cf. `:617-621`);
resident ≤2 GB (4-layer arithmetic); deleted-needle ≤1/20; shuffled ≤2/20; causality
bit-identity PASS; frame positions ≤4,095 all spans.

**Kill criteria (any ⇒ CLOSE the SGF-field direction in our stack):**

- Deleted-needle >1/20 or causality fails ⇒ vacuous/leaky, stop immediately (W2 redux).
- SGF-field needle <18/20 @256k **while SGF+oracle ≥18/20** ⇒ field does not carry exact
  detail; SGF-in-our-stack reduces to a text KV store. Do not tune merge heuristics
  (that is W1); the only remaining SGF question becomes decode-level recall-vs-RAG,
  a different proposal needing its own spec.
- SGF+oracle also <18/20 ⇒ frame/merge destroys even exact recalled KV (position-frame
  or re-rotation bug class) — kill, do not iterate.
- Relerr >5% or needle mass <0.95 @256k in SGF-field ⇒ representation error is the
  0.838 ceiling renamed (W3 moved) — kill.
- Wall >1.5× ⇒ the 19 MB is bought with per-token CPU work (PAPER §10 shape) — kill
  unless a batched-absorb variant is pre-registered as a *new* experiment, not a tweak.

**Budget (arithmetic, exp1-4 schedule):** 20 episodes × (32k+64k+128k+256k) ≈ 9.6M token
replays per arm, offline on captured tensors — minutes-to-~1 GPU-h; no model forward
beyond the existing capture. If any gate passes, next step is *not* more layer tuning:
it is the decode-level question (lexical recall + rehydration through the full model on
a corrected-harness needle ≥18/20 @256k, ≥16/20 @1M, ≤2 GB, wall-gated), which is where
PAPER §9 says their remaining misses live.

## 6. Bottom line

SGF's genuinely transferable ideas for us are narrow and already partly ours: pre-RoPE
merge space (exact inverse rotation — adoptable in any future compression work), the
bounded read-position frame (a cleaner answer to our 2× RoPE extrapolation than YaRN
ramping, at the price of a smaller exact window), and the discipline of reporting disk
store separately from resident state. The headline claim — training-free, fixed 19 MB,
full-suite parity to 4M — rests on an undisclosed merge cost, an undisclosed lexical
recall scorer tuned on the benchmark's own dev slice, no ablations, and n=5/task at
depth, all single-author self-reported. On our measured geometry each of our three walls
reappears inside it under a new name. Run §5; let the deleted-needle control decide.

## 7. Results: decisive proto test (MEASURED, 2026-12-15)

Tool: `tools/lsa_msa2_proto.py --sgf` (proto only, no `src/` edits). Artifacts:
`runs/sgf_proto/exp_sgf.{json,md}`. Setup: L11 of
`runs/sft_posttrain_full_r2/ckpt.pt`, 262,144 tokens of
`data-pretrain-bound/train.bin@200000000`, 1,024-token capture windows through
`GQA._project` (verify_maxdiff 0.0), 20 episodes/span at 32k/64k/128k/256k,
needle = section 5 construction (64 tokens, cosine 0.9, median block-mean norm).
GPU poll at capture: 1,211 MiB used on GPU0 (<2 GiB gate), capture on `cuda:0`
in 28.9 s (earlier polls in this session showed 2,197-2,771 MiB foreign; capture
ran only after the in-tool poll verified <2 GiB). Arm wall: CPU torch, 4 threads
(like exp1-4), OMP/MKL/OPENBLAS pinned to 4. Total wall 662 s. Capture cache
134,629,441 B on disk/tmpfs, reported separately from resident (never folded in).

**DESIGN pins (paper undisclosed, labelled in artifacts):** merge cost =
pre-RoPE key distance only (no read-protection/topic/heavy-last/stale terms);
per bridge-64 batch, disjoint lowest-distance pairs greedily from the 16,384
smallest candidate pairs (fallback: full upper-triangle order), total order
(cost, lo, hi); mass bias `log(1+M)` on wells only; no anchor tier, no sink
filter, no frame rotation (raw pre-RoPE replay like exp1-4: kappa = raw_k,
positions tracked for mass/provenance but not presented, so the frame-position
gate is not applicable in this replay); oracle-arm wall excludes text-store
selection/rehydration (quality upper bound only). Mass conservation error 0.0
at every span (sum of well masses = absorbed tokens, per KV head).

| span | arm | hit/20 | rec@32kv | share_cont | share_frac | mass_full | cap_total | relerr | readx | cadx | worstx | scan% |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32k | E0 (8192) | 0 | 0.000 | 0.0000 | 0.0000 | 0.9404 | 0.0053 | 0.3872 | 1.00 | 1.00 | 1.00 | 25.00 |
| 32k | E0b (2048) | 0 | 0.000 | 0.0000 | 0.0000 | 0.9404 | 0.0000 | 0.2508 | 0.28 | 0.28 | 0.28 | 6.25 |
| 32k | SGF | 20 | 1.000 | 0.9493 | 0.9493 | 0.9404 | 1.0000 | 0.0103 | 0.38 | 0.40 | 1.75 | 7.81 |
| 32k | SGF+oracle | 20 | 1.000 | 0.9548 | 0.9548 | 0.9404 | 1.0000 | 0.0091 | 0.33 | 0.35 | 1.70 | 8.01 |
| 256k | E0 (8192) | 0 | 0.000 | 0.0000 | 0.0000 | 0.8231 | 0.0008 | 0.2194 | 1.00 | 1.00 | 1.00 | 3.12 |
| 256k | E0b (2048) | 0 | 0.000 | 0.0000 | 0.0000 | 0.8231 | 0.0000 | 0.2238 | 0.23 | 0.23 | 0.23 | 0.78 |
| 256k | SGF | 20 | 1.000 | 0.9508 | 0.9508 | 0.8231 | 1.0000 | 0.0475 | 0.47 | 0.48 | 1.70 | 0.98 |
| 256k | SGF+oracle | 20 | 1.000 | 0.9543 | 0.9543 | 0.8231 | 1.0000 | 0.0422 | 0.28 | 0.30 | 1.52 | 1.00 |

Hit definition: mean-head needle share (wells containing needle tokens, frac
weighted by prov/mass) >= 0.5. `cap_total` for SGF is 1.0 by construction
(wells+window cover every token once); the discriminative mass gate is the
needle share. @64k SGF hit 20/20, share 0.9984, relerr 0.0130; @128k hit 20/20,
share 0.9969, relerr 0.0187 (full table in artifacts).

**Controls.** Needle-deleted: 0/20 at every span (gate <=1/20 PASS).
Causality: PASS (t=16384, flipping all tokens after t leaves wells and read
output bit-identical, 512 wells/head). Shuffled-share (needle present,
shuffled query, share >=0.5): 20/20 @32k, 20/20 @64k, 11/20 @128k, 16/20 @256k
(gate <=2/20 FAIL). Supplementary diagnostics (in `exp_sgf.json` under
`diagnostics_shuffled`, primary numbers unchanged): exact-oracle shuffled share
(window2048 + exact needle tokens, no wells) fires 20/20, 20/20, 16/20, 20/20;
exp1-4-style shuffled (needle deleted first, proto lines 685-695, then shuffled
query) fires 0/20 at every span; cos(mean pooled query, span-end query) =
0.769 @256k (L11 queries are near position-invariant in this capture). The
shuffled-share control is therefore non-discriminative in this geometry: exact
attention fails it the same way. It is reported as measured, not waived.

**Wall @256k** (vs E0 read mean 6.14 ms/query, CPU 4 threads): SGF read 0.47x
(2.86 ms), cadence-64 0.48x, per-token total 0.48x (absorb 0.119 ms/token,
7.6 ms per bridge batch), worst per-query (read + one full absorb batch) 1.70x,
reported separately with no cadence hiding. Absorb estimate = shared prefix
build + mean per-episode continuation build over absorbed tokens.

**Resident:** SGF wells+window bf16 = 1,323,008 B/layer (window 1,048,576 B +
wells 274,432 B), 5,292,032 B = 0.0049 GiB extrapolated to 4 GQA layers (gate
2 GB PASS). Oracle pool adds 32,768 B/layer. Disk (capture cache 134.6 MB)
excluded from resident, reported separately above.

**Merge pathology note (MEASURED, @256k deleted field):** well masses per KV
head have median 2, mean 508, p90 17, max 156,444 / 166,826. Key-distance-only
merging creates runaway mega-wells (the paper's undisclosed heavy-last term is
exactly the guard omitted here), while most wells stay near-singletons. The
needle survives as exactly one pure well per KV head (mass 64, prov 64,
episode 0 diagnostic) because its 64 synthetic keys are near-identical and
merge among themselves first. That structure is maximally favorable to the
field and does not resemble diverse natural needle tokens.

**Gates @256k:** needle 20/20 PASS, mass (containing) 0.9508 PASS (margin
0.0008), relerr 0.0475 PASS (margin 0.0025), wall read/cadence/per-token PASS,
resident PASS, deleted PASS, causality PASS, mass conservation PASS,
shuffled-share FAIL (16/20). Field-vs-oracle gap is negligible (share 0.9508
vs 0.9543, relerr 0.0475 vs 0.0422): the field tier carries this synthetic
needle essentially as well as exact recall does.

**Verdict: FIELD-DEAD-RECALL-ONLY** by the pre-registered code mapping
(field gate fails, oracle needle 20/20 passes), triggered solely by the
shuffled-share gate. The label's usual meaning (field misses the needle,
recall tier carries it) is not what happened: field needle is 20/20.
Judged by the exp1-4 operational shuffled definition (deleted+shuffled, 0/20)
and the section 5 wall definition (cadence/per-token), every prompt gate
passes. The subagent does not waive the pre-registered shuffled-share gate;
the manager/auditor decides whether FIELD-PASS or the mechanical label
stands. Worst-flush wall 1.70x and the mega-well pathology above are the
remaining reasons not to read this as a clean pass.

## 8. Results: SGF field on real far segments (MEASURED, 2026-12-16)

**Amended-verdict note (manager decision).** Section 7's `FIELD-DEAD-RECALL-ONLY`
label was triggered solely by the shuffled-share gate. That control is
non-discriminative in this geometry: the exact-oracle shuffled share (window2048 +
exact needle tokens, no wells) also fires 20/20, while the exp1-4 operational
definition (needle deleted first, then shuffled query) fires 0/20 at every span
(section 7 diagnostics). Under the manager's amended definition the shuffled-share
gate does not carry the verdict. This section instead runs the decisive follow-up:
real far segments taken from exact attention on the real stream, replacing the
synthetic identical-key needle whose pure-well structure (one well, mass 64,
prov 64) was maximally favourable to merging.

Tool: `tools/lsa_msa2_proto.py --real-segments` (proto only, no `src/` edits;
existing `--sgf` arms untouched). Artifacts: `runs/sgf_proto/exp_sgf_real.{json,md}`.
Same capture basis as section 7 (L11, `runs/sft_posttrain_full_r2/ckpt.pt`, 262,144
tokens of `data-pretrain-bound/train.bin@200000000`, 1,024-token windows, raw
pre-RoPE fp32 replay, verify_maxdiff 0.0), with a denser query cache
(`--extra-queries 16384`, fixed seed; GPU poll 1,211 MiB < 2 GiB, capture on
`cuda:0` in 11.4 s, cache reused by the measured run). Total wall 2,232.7 s
(CPU torch, 4 threads; OMP/MKL/OPENBLAS pinned to 4).

**DESIGN pins (fixed before arm results).** Candidates per span: captured queries
in the last 4,096 tokens. Exact full attention over `[0,p]`; top far segment =
argmax mean-head mass over contiguous 64-token windows fully outside the 8,192
window; qualify iff mass >= 0.20. Evaluated set: all qualifying if <= 32, else 32
evenly spaced in position order. Arms: E0 exact-window-8192; SGF (exp_sgf pinned
cost: key distance, `log(1+M)` bias, bridge-64, 512 wells/KV head, window 2,048);
SGF_HEAVY adds one protective term, lambda = 1.0 pinned,
`cost = dist/mean(||k||^2) + lambda*max(m_i,m_j)/mean(m)`. Captured share =
frac-weighted SGF segment mass / exact segment mass (mean over 12 heads).
Deleted control: rebuild from the pre-segment snapshot with segment k/v zeroed
pre-absorb, prov=1 on those tokens; accidental hit iff deleted ratio >= 0.5.
Bridge remainder (<64 tokens before the 2,048 window) read exact. Gates @256k
(medians over evaluated queries): captured >= 0.95, relerr <= 0.05, deleted
hits <= 1/20 (generalised max(1, 5% of run)).

| span | screened | qualifying | run | E0 med_ratio/relerr | SGF med_ratio/relerr | SGF_HEAVY med_ratio/relerr |
|---:|---:|---:|---:|---|---|---|
| 32k | 256 | 33 | 32 | 0.0000 / 0.2053 | 1.2772 / 0.1360 | 0.0001 / 0.2942 |
| 64k | 256 | 80 | 32 | 0.0000 / 0.5320 | 0.8110 / 0.2884 | 0.0652 / 0.5763 |
| 128k | 262 | 64 | 32 | 0.0000 / 0.6558 | 0.2627 / 0.4185 | 0.0000 / 0.5759 |
| 256k | 295 | 24 | 24 | 0.0000 / 0.7497 | 0.0044 / 0.3899 | 0.0000 / 0.5300 |

Well masses per KV head (median/max): SGF @256k median 2, max 154,048 / 166,950
(growing with span: 19,417 / 18,593 @32k); SGF_HEAVY @256k median 520 / 527, max
865 / 866 (mega-wells removed at every span). Mass conservation error 0.0
everywhere. Deleted control: 0 accidental hits at every span, both variants
(median deleted ratio 0.0000). Causality (t=16384, flip all after t): PASS for
both variants, wells and output bit-identical. Wall @256k vs E0: cadence-64
0.43x (SGF) / 0.44x (SGF_HEAVY); worst per-query (read + one full absorb batch)
2.26x / 2.57x, reported without cadence hiding, as in section 7. Resident
1,323,008 B/layer, 5,292,032 B over 4 GQA layers (gate 2 GB PASS); dense capture
cache 159,521,907 B on disk/tmpfs, separate.

**Verdict: REAL-FIELD-DEAD.** @256k both variants fail the share and relerr gates
by large margins (SGF 0.0044 / 0.390; SGF_HEAVY ~0.0000 / 0.530; gates >= 0.95 /
<= 0.05); the deleted-control gate passes (0/24). Not THIN: 24/295 candidates
qualify @256k (33/80/64 at smaller spans), pool median top-far-segment mass
0.102-0.172, so real far mass at L11 is not rare under this definition. The base
field's captured ratio decays monotonically with span (1.28 -> 0.81 -> 0.26 ->
0.0044) as mega-wells grow, unlike the synthetic needle of section 7. Heavy-last
removes the mega-wells yet capture collapses further: in this replay the runaway
well acted as a merge sink, and distributing merge pressure uniformly dilutes
segment wells. Key-distance runaway was therefore not the binding defect for
real-segment capture, and the pinned protective term does not rescue the field.
No retuning was done after seeing results; lambda = 1.0 was pinned beforehand.

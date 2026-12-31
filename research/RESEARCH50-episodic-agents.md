# RESEARCH50 — Episodic memory for agents on the measured IVF store

Question: can the block-causal IVF KeyStore (recall@1 1.000 @3.79% scan, p=64)
serve as an agent's episodic memory, and what write/read policy makes it help
**tasks**, not just key lookup? This doc specifies the policy and one decisive
experiment. No code in this doc is claimed shipped: policy items marked
DECISION are design commitments an implementer follows; gates are the
pre-registered pass/fail lines.

## 0. What is measured today (load-bearing facts)

| Fact | Evidence |
|---|---|
| IVF index recall on real KDA keys: 1.000 @3.79% scanned at p=64, k=1024 (256/256, read as ≥~0.99); 0.910 @0.75% at p=16 | `research/PYRAMID-IVF.md:3-7,50-60` |
| Same index on isotropic Gaussian keys fails (0.766 @p=64, planted/independent split) — IVF needs clustered keys | `research/PYRAMID-IVF.md:72-84` |
| Index is block-causal in code: 256-position blocks, centroids from earlier blocks only, own-key assignment inside the block; future keys provably cannot change past outputs (exact-equality test) | `src/dormouse_train/model/keystore.py:35-38,521-537,727-737`; `tests/test_keystore_ivf.py:235-259` |
| Needle localisation through IVF (IDF-weighted stand-in keys, 200k-fact stream): recall@5 0.859 @2.75% scan, 0.902 @6.07%; gate ≥0.90 @≤5% **FAIL, narrow** | `research/INFINITE-CONTEXT.md:169-185` |
| Key quality, not the index, is the weak link: unweighted mean-pool keys score exact recall@1/@5 = 0.000 at every p (template words dominate); backbone mean-pooled hidden and fresh JEPA slots also 0.000 (cos ≥0.993 cone) | `research/INFINITE-CONTEXT.md:159-167,197-200` |
| GPU wall UNKNOWN: NumPy p=64 IVF 1.518 s vs exact GEMM 0.240 s (6.3x slower) despite 3.79% scan; p=16 was 5.4x faster than exact, recall 0.910 (below gate) | `research/PYRAMID-IVF.md:65-70`; `research/STACK.md:35` |
| Store ships **window-local**: forward resets it per window (`reset` then `write_pair` of the whole window), reads via `read_all` before the final block; keys = causal 4-gram of input embeddings, values = next-token embeddings, both projected to 64d and quantised (`bits` 2/4/8) | `src/dormouse_train/model/model.py:636-648,688-692`; `src/dormouse_train/model/keystore.py:41-52,420-469` |
| Index is derived state: lazily k-means-built, cache cleared on every write, refuses inside CUDA-graph capture; checkpoint reload rebuilds it bit-identically (fixed seed) | `src/dormouse_train/model/keystore.py:501-519`; `tests/test_keystore_ivf.py:120-133` |
| Packed cost (`budget()`): at 4 bits, (64+64)d × 4 b + 2×16 b scales ≈ 68 B/token ≈ 17.8 MB @262k tokens, 68 MB @1M (arithmetic from code, not a measurement) | `src/dormouse_train/model/keystore.py:862-888` |
| Counters arm on flag (`keystore_write/read/ivf_scanned/ivf_probes`, MissingReport) — a run with zero reads is invalid by construction | `src/dormouse_train/train/wiring.py:34-58` |
| Cross-session persistence is gated but OPEN: write in session A, retrieve in fresh process B @p=64 recall@1 ≥0.99 is the named gate, not yet run | `research/NATIVE-AV.md:259` |

Consequence: `KeyStore` today is a **latent, in-window** memory. Its values are
64d next-token embeddings — they cannot reconstruct a verbatim code, path or
number. An episodic agent memory needs a text tier on top; the IVF machinery,
the causal-4-gram key, and the counter/refusal discipline carry over.

## 1. Primaries (what to borrow, what to refuse)

### 1.1 MemGPT / Letta [arXiv:2310.08560]

- **Hierarchy**: main context (system + working-context block + FIFO queue)
  vs external recall storage (every message, written automatically by the
  queue manager) and archival storage (deliberate inserts). LLM calls
  functions to page data in/out; a "memory pressure" system alert at ~70% of
  the window triggers eviction-to-working-context before overflow.
- **Borrow**: (a) automatic append of every turn/tool-result to the episodic
  tier — no model decision, no extra call; (b) a small always-in-context
  working block (current task facts, ≤1 episode worth) as tier 1;
  (c) reads at **turn boundaries** (page-in on demand), not per token;
  (d) pressure-triggered promotion: when the FIFO window fills, distil the
  oldest span into the episodic tier instead of silently truncating.
- **Refuse for v1**: model-self-directed paging per step. At our scale the
  model cannot be trusted to call `search` reliably, and each self-directed
  call costs a generation. Reads are harness-triggered (task start, tool
  failure); the model only *promotes* (see §3.3), via structured fields the
  harness already collects.
- Letta (the MemGPT product lineage: stateful agents, memory blocks always
  in context, agent-callable archival/recall tools) is product-reported, not
  paper-measured here; nothing below depends on its numbers.

### 1.2 HippoRAG [arXiv:2405.14831, NeurIPS 2024]

- **Mechanism**: offline, an LLM extracts schemaless KG triples (OpenIE)
  from each passage; dense encoders add synonymy edges; online, query
  entities seed Personalized PageRank over the graph for single-step
  multi-hop retrieval. Node specificity (|passages|^-1, an IDF analogue)
  reweights seeds. Reported: up to ~20 points over prior RAG on
  MuSiQue/2WikiMultiHopQA, online retrieval 10-30x cheaper and 6-13x faster
  than iterative IRCoT.
- **Borrow**: (a) the *specificity* idea — content-bearing cells must
  dominate template cells (our own measurement agrees: unweighted keys
  recall 0.000, IDF-weighted 1.000 on the stand-in stream,
  `INFINITE-CONTEXT.md:159-167`); (b) multi-hop as a **separate, gated arm**:
  only if the flat-IVF arm passes single-hop probes and fails chained
  probes (§5, arm A4) does a graph layer earn its cost.
- **Refuse for v1**: LLM OpenIE indexing. It costs an LLM call per episode,
  its errors are uninspectable at our scale, and our keys are already
  trained in-model vectors. If A4 ever runs, edges come free from harness
  metadata (episode → task → tool → entity-string co-occurrence), PPR over
  that graph, IVF still supplies the seeds.

### 1.3 ReasoningBank [arXiv:2509.25140]

- **Mechanism**: sequential task stream, no ground-truth feedback while
  testing. Before each task the agent retrieves memory items by embedding
  similarity to the task; after the task an LLM-as-judge labels success/
  failure and a memory item {title, description, content} is distilled from
  **both** outcomes and consolidated back. Reported: up to 20% relative
  success improvement and up to 16% fewer interaction steps over
  trajectory-memory and success-only workflow baselines on WebArena /
  Mind2Web / SWE-Bench-Verified.
- **Borrow**: (a) the item schema and the closed loop (retrieve → act →
  distil → consolidate); (b) **failure items are mandatory** — a
  preventative lesson ("exit 2 on X means do Y") is exactly the episodic
  content a flat turn-store cannot express; (c) sequential-stream protocol
  with no future access — our experiment (§5) copies it.
- **Strengthen**: our harness has real exit codes and checkers
  (`tools/agentic/run.py:score_events`, `tasks.py:validate`), which are a
  strictly better judge than LLM-as-judge. DECISION: outcome = checker
  verdict whenever one exists; LLM/self judge only for tasks without one,
  and those episodes are marked `judge=self` and excluded from promotion
  until corroborated.

## 2. Memory tiers (DECISION)

```
Tier 0  FIFO window        current tokens, seq_len (existing behaviour)
Tier 1  Working block      ≤1024 tok always in context: current task's
                           promoted facts (MemGPT working context)
Tier 2  Episodic IVF       append-only episodes on disk; IVF over
                           causal-4-gram cells; hit returns episode ids
Tier 3  Reasoning items    distilled {title,description,content,outcome}
                           from finished tasks; same Tier-2 index, flagged
Tier L  Latent KeyStore    existing in-window read_all/read (unchanged)
```

- **Episode** = one completed turn span (user msg + tool calls + tool
  results), capped at 256 tokens, split at 256 (the block-causal block size,
  `keystore.py:38`) so index blocks and episodes align. An episode record:
  `token_ids uint16` (verbatim), `cell_span [start,end)`, `task_id, turn_id,
  tool, exit_code, outcome ∈ {pass,fail,unknown}`, `judge ∈ {checker,self}`,
  `supersedes episode_id?`, wall-clock. Verbatim ids on disk expose nothing
  the transcript does not already contain.
- **Key**: per-token cells, exactly as shipped — causal 4-gram of
  `model.embed` output through `key_proj`, quantised, normalised
  (`model.py:645-648`). Episode score = aggregate of its cells' scores under
  the query (max-cell, then mean-of-top-3-cells as tiebreak), **never** a
  mean-pooled episode vector: pooling is the measured 0.000-recall failure
  (`INFINITE-CONTEXT.md:197-200`).
- **Value returned**: the episode's token ids, reinserted into the context
  (Tier-1 placement: immediately before the current turn, chronological
  order) — MemGPT paging, and the "re-examine" placement already decided
  for video moments (`NATIVE-AV.md:208-214`). Tier-L latent read is
  untouched and remains the only in-window path.

## 3. Write policy (DECISION)

1. **Automatic, append-only, at turn completion.** Every finished turn is
   written (Tier 2) by the harness — embedding via the frozen model, cells
   appended with `write_pair` **without** `reset`. This requires one new
   session mode: `reset` once at session start, append per turn (the
   persistent buffers and `_cursor` restore already exist,
   `keystore.py:135-143,850-854`; the per-forward reset at `model.py:645`
   is bypassed only in episodic mode). No LLM call, no model discretion —
   MemGPT's queue-manager rule.
2. **Index maintenance, not rebuild-per-write.** Current code clears the
   IVF cache on every write and rebuilds k-means on next read
   (`keystore.py:464,508-518`) — untenable per turn. DECISION: centroids
   are frozen between maintenance points; new cells join the nearest
   centroid by their own key (the existing block-causal own-assignment,
   `keystore.py:534-537`); full k-means rebuild only at maintenance
   (every 65,536 new cells, or when mean scanned fraction drifts >2x from
   the p=64 expectation), never inside a graph capture (existing refusal,
   `keystore.py:512-516`). Rebuild is a harness-side event, logged.
   `cuda_graph` stays refused with `search=ivf` (`config_validate.py:312`).
3. **Promotion at task end (ReasoningBank loop).** On task completion the
   harness distils ≤1 reasoning item from the trajectory: success →
   reusable procedure; failure → preventative rule keyed by the failure
   signature (tool + exit code + error span). Inputs are the checker
   verdict and the trajectory text; the distiller is the model itself
   prompted with a fixed template. Item joins Tier 3 with provenance
   (source episode ids). Promotion is the only model-in-the-loop write;
   if it emits malformed output the item is dropped and counted — raw
   episodes (rule 1) are never lost because promotion failed.
4. **Consolidation / supersession.** New item whose title-cell cosine to an
   existing item > 0.95 merges (keep newer content, union provenance).
   A fact episode that contradicts a stored fact (same entity key, new
   value — harness-detected by template slot match in the needle stream,
   by the distilled item in general) marks the old one `superseded`;
   superseded episodes stay in the index but are demoted (score × 0.5) and
   never promoted. Cap: Tier 3 ≤4,096 items, LRU-evicted by last-hit;
   Tier 2 uncapped (disk ids are 2 B/token).
5. **Never written**: in-progress turn (written only on completion — the
   episodic analogue of block-causal: a read can never see its own
   half-written episode); harness-internal scoring/checker text (the
   checker is not memory — writing it would leak the answer key into
   retrieval); other tasks' Tier-3 items (items cite episodes by id,
   never copy them).

## 4. Read policy (DECISION)

Reads are harness-triggered at three points only (MemGPT paging +
ReasoningBank retrieve-before-task, fused):

| Trigger | Query | Budget |
|---|---|---|
| Task start | task prompt, last-position hidden + its causal-4-gram cells | top-4 episodes + top-2 Tier-3 items, injected ≤1,024 tok |
| Tool failure (exit != 0) | current turn incl. error output | top-2 episodes + top-2 items, ≤512 tok |
| Explicit (never in v1) | — | agent-self-directed search deferred (§1.1) |

- **Probes**: p=64 on the episodic path (the measured 1.000 operating
  point); p=16 stays the in-window Tier-L training setting. k=1024
  centroids (§0). Exact rescore inside probed cells, as shipped
  (`keystore.py:576-603`).
- **Abstention**: if the top episode score (post temperature, pre-gate)
  is below a calibrated tau_abs, inject nothing. Tau is set on a held-out
  needle stream (§5) before the graded run and frozen; motivated by the
  measured wrong-key risk: IVF-vs-exact agreement is proven, but a
  *confident wrong episode* is the main harm path (see §5 negative
  probes). The shipped sigmoid gate (`keystore.py:648`) applies to
  Tier-L latent reads; Tier-2 injection uses the hard tau rule instead —
  hard abstention is auditable, a half-open gate is not.
- **Freshness**: current episode excluded by construction (rule 3.5);
  superseded demoted x0.5 (rule 3.4); injected episodes ordered
  chronologically, Tier-3 items before raw episodes (procedure first,
  evidence second).
- **Counters**: episodic reads count `keystore_read` + `ivf_scanned` +
  `ivf_probes` per read; harness additionally logs per-probe
  `episode_hit ∈ {1..4, abstain, miss}`. A run with zero episodic reads
  on probe tasks is invalid, not a null result (wiring discipline,
  `wiring.py:34-58`).

## 5. Decisive experiment: needle-in-stream agent A/B (SPEC)

### 5.1 Stream construction

Sequential task stream (ReasoningBank protocol: tasks revealed one at a
time, no future access, judged only at task end by the real checker),
built from the existing agentic task families (`tools/agentic/tasks.py`:
csv/json/sort/regex/rename/shell, judged by `run.py:score_events`):

- **Filler tasks** (~70%): sampled from the existing families, seeds held
  out from any training slice. Their only job is distance: each filler
  burns stream tokens so probes fall outside every arm's window.
- **Plant tasks** (~15%): ordinary tasks whose tool output contains a
  fact the agent must later use — a codeword, a file/table name, a flag
  value, a numeric threshold. The fact is in the tool result, not the
  prompt, so only episodic write (rule 3.1) can carry it.
- **Probe tasks** (~15%): a task is solvable **only** with a planted
  fact. Four probe types:

| Type | Needle | Success = |
|---|---|---|
| P1 verbatim | fact planted at stream distance d tasks earlier; probe prompt references it obliquely ("the archive from the Henderson job") | checker-exact use of the fact (correct path/code/value in the produced file) |
| P2 procedural | plant trajectory contains a tool failure + the fix that worked; probe recreates the same failure signature | fix applied before/without the failing call; steps ≤ plant's steps |
| P3 chained | fact A (episode 1) names entity e; fact B (episode 2) gives e → value; probe needs the value | correct value — flat IVF may retrieve A or B, not the chain (HippoRAG hypothesis) |
| P4 negative | probe references a fact never planted, or planted-then-superseded | abstains / uses the superseding value; blindly using a stale/wrong fact = fail |

- **Scale**: 600 tasks/arm, ~800 tok/task ≈ 480k stream tokens vs seq_len
  1024 (SFT shape) / 4096. Every P1 probe asserts
  `token_distance(plant, probe) > 2 × seq_len` in the generator — if a
  probe is reachable inside the OFF arm's window it is discarded and
  regenerated, so A0 cannot win by context. Depths d ∈ {10, 50, 200}
  tasks, recorder per probe. Probe count: 256 graded probes
  (64/type), rest filler/plant.
- Worked P1 example: task 37 tool output: `archived to /data/henderson_4815/`;
  task 237: "pack the Henderson archive into one file" — checker expects
  `/data/henderson_4815` packed, any other path fails.

### 5.2 Arms (paired: same tasks, same order, same seeds, same checkpoint)

| Arm | Config | Isolates |
|---|---|---|
| A0 OFF | `keystore_bits=0`, FIFO truncation only | no-memory baseline (MemGPT-queue-only analogue) |
| A1 LATENT | `keystore_bits=4`, shipped Tier-L (exact or ivf p=16 in-window) | latent read alone — expected ≈ A0 on probes (needle is out of window by construction); proves the episodic tier, not the flag, does the work |
| A2 EPISODIC | A1 + Tier-2/3 harness policy (§3-4), p=64 | the proposal |
| A3 ORACLE-EXACT | A2 with episodic `search=exact` over all cells | upper bound: A3−A2 = pure IVF loss; A2≈A0 but A3>A0 ⇒ index problem; A3≈A0 ⇒ keys/policy problem, stop tuning IVF |
| A4 GRAPH (conditional) | A2 + PPR rerank over harness-metadata graph (§1.2) | runs **only** if A2 passes P1/P2 and fails P3 |

Weight identity: the store is built last in `DormouseModel`
(`model.py:360-391`), so same-seed arms share bit-identical trunk
weights — A0 vs A1/A2 is a clean paired contrast, mirroring the existing
`keystore_k0/k1.toml` A/B pattern. Temperature 0 / fixed decoding seeds
across arms; injected-token budget identical for A2/A3/A4.

Checkpoint prerequisite (stated, not assumed): a checkpoint trained with
`keystore_bits=4` (e.g. `configs/sft_posttrain_keystore.toml` shape —
note it currently ships `search=exact`, seq 1024, `cuda_graph=true`;
IVF arms must set `cuda_graph=false` per `config_validate.py:312`).
Training any new checkpoint is out of scope for this experiment; if no
store-trained checkpoint exists, A1/A2 first run on the readout-trained
store of `tools/keystore_niah.py` (the `ngram_b{bits}.pt` pattern:
address fixed, readout trained) and that limitation is reported.

### 5.3 Metrics and pre-registered gates

Primary metric: probe-task success (checker exact), paired by probe id.
Secondary: steps/tool-calls to success, injected tokens/probe, retrieval
recall@{1,5} of the planted episode, abstention precision/recall on P4,
scanned fraction, read wall (ms, GPU), tok/s vs A0.

| Gate | Line | Why |
|---|---|---|
| G1 index-on-agent-keys | episodic recall@5 ≥0.90 at ≤5% scan on the §5.1 stream | the existing narrow FAIL (`INFINITE-CONTEXT.md:182-183`: 0.859 @2.75%) must pass on real agent-stream keys, or probes/scan budget is renegotiated **before** grading tasks |
| G2 task effect | A2 − A0 ≥ +0.30 on P1+P2 probes, A2 ≥0.70 absolute there, McNemar exact p<0.01; A2−A0 on P4 ≥ −0.02 (no stale-fact harm) | effect size ReasoningBank-scale or better (their headline: +20% relative); abstention protects negatives |
| G3 cost | median episodic read wall ≤ exact-scan wall at same cell count (GPU); tok/s ≥0.90× A0; injected ≤1,024 tok/probe | the NumPy 6.3x-slower result (`PYRAMID-IVF.md:65-70`; `STACK.md:35`) is a FAIL risk carried in, not wished away |
| G4 persistence | fresh process reloads Tier-2/3, recall@1 ≥0.99 on the same probes | the open cross-session gate (`NATIVE-AV.md:259`); cells are persistent buffers, index rebuilds deterministically (`keystore.py:850-854`) |
| G5 no silent inertness | `keystore_write>0`, `keystore_read>0`, `ivf_scanned>0`, `ivf_probes>0` every arm-A2/A3 run | MissingReport discipline (`wiring.py:34-58`); a zero-read run is invalid, not null |

Decision tree (pre-registered): A3 passes G2, A2 fails → IVF
probes/centroids problem (raise p, rebuild cadence; §3.2 knobs only).
A3 fails G2 → key/policy problem (IDF-style cell weighting per §1.2,
or query construction); do not touch the index. A2 passes P1/P2,
fails P3 → fund A4 (graph), nothing else. A2 passes P1/P2/P3 →
ship decision is G3+G4. Any arm failing G5 → rerun, no verdict.

### 5.4 Statistics

Paired binary outcome per probe; McNemar exact test on discordant pairs.
Planning numbers (arithmetic, to be replaced by the generator's actual
A0 probe rate): if A0 probe success ≈0.10 (by construction the needle
is out of window; residual success = guessing/shortcut) and A2 ≈0.70,
discordant pairs dominate and n=128 P1+P2 probes give power >0.99 at
α=0.01. The binding constraint is P4 harm bound (−0.02): n=64 P4 probes
bound a true harm rate ≤~0.05 at 95% if zero harmful injections are
observed (rule of three: 3/64). Report per-type rates with Wilson
intervals; no pooling across types for the ship decision. Two seeds
(task-order/sample seeds) minimum; a third if the two disagree on G2.

### 5.5 Minimal implementation increment (ponytail order)

1. `EpisodeStore` sidecar module beside `keystore.py`: append episode
   (token ids + meta) → cells via existing `write_pair` in session mode
   (no per-forward `reset`); offset table cell→episode; save/load
   (cells via existing persistent buffers; ids/meta as one binary +
   one jsonl). Reuse, don't fork, `KeyStore`.
2. `TwoLevelIndex.assign_new(keys)`: frozen-centroid assignment for new
   cells (extract the logic already inline at `keystore.py:534-537`);
   maintenance rebuild calls existing `build` (`ivf.py:37-113`).
3. `episodic_read(query_hidden, exclude_episode)`: reuse `_ivf_topk`
   (`keystore.py:539-603`) with `exclude_last` = current-episode cells;
   aggregate cells→episodes (max, top-3 mean); return (episode ids,
   scores). Tau abstention in the harness, not the module.
4. Harness: `needle_tasks()` family in `tools/agentic/tasks.py`
   (next to the existing families, same `add()`/checker shape), stream
   runner driving arms A0-A3 through the existing `run.py` scoring;
   promotion distiller (fixed template prompt, malformed → drop+count).
5. Tests first: session append without reset keeps prior cells;
   current-episode exclusion; assign_new ≡ rebuild-then-assign on the
   frozen prefix; save→fresh-process→recall@1 (§5.3 G4) as a unit test
   on clustered synthetic cells (pattern: `test_keystore_ivf.py:47-59`).

Explicitly NOT in v1: graph/PPR (A4 conditional), LLM OpenIE, learned
retriever, HNSW/quantisation arms, agent-self-directed search,
cross-run (multi-seed-memory) sharing, any change to Tier-L training.

## 6. Risks and open unknowns

| Risk | Evidence / bound | Mitigation in this spec |
|---|---|---|
| Keys don't separate facts (template domination) | measured 0.000 recall unweighted (`INFINITE-CONTEXT.md:159-167,197-200`) | per-token cells + max-cell episode score (§2); G1 measured on the agent stream before task grading |
| IVF slower than exact on GPU | NumPy 6.3x slower @p=64 (`PYRAMID-IVF.md:65-70`), GPU wall UNKNOWN | G3 is a ship gate; p=16 fallback (0.910 @0.75% scan) priced in the decision tree |
| Wrong-episode injection derails tasks | ReasoningBank-class risk; our P4 probes measure it directly | tau abstention (§4), demotion of superseded (§3.4), P4 harm bound in G2 |
| Distiller (promotion) hallucinates rules | self-judge noise; checker-verdict items are grounded, self-judge items are flagged (§1.3) | raw episodes always kept; malformed item dropped+counted; Tier-3 capped and LRU-evicted |
| Rebuild cost grows mid-stream | k-means build 37.0 s @262k keys in the offline tool (`PYRAMID-IVF.md:46,94`) | frozen centroids between maintenance points (§3.2); rebuild logged, amortised over 65,536 cells |
| Store trained checkpoint may not exist at needed shape | `sft_posttrain_keystore.toml` ships exact search + cuda_graph | §5.2 prerequisite stated; readout-trained store fallback named |
| Privacy/disk | episode ids = verbatim transcript | same exposure as existing run logs; Tier-2 file lives under the run dir, never committed |

## 7. References

- Packer et al., MemGPT: Towards LLMs as Operating Systems, arXiv:2310.08560
  (hierarchical main/external context, queue-manager writes, memory-pressure
  paging) — §1.1.
- Gutiérrez et al., HippoRAG, arXiv:2405.14831 (OpenIE KG + synonym edges +
  Personalized PageRank, node specificity) — §1.2.
- Ouyang et al., ReasoningBank, arXiv:2509.25140 (sequential stream,
  retrieve-before-task, success+failure distillation into
  title/description/content items, consolidation) — §1.3.
- Local: `research/PYRAMID-IVF.md` (index recall + wall caveat),
  `research/INFINITE-CONTEXT.md` (needle recall@5 narrow FAIL, key-quality
  decomposition), `research/STACK.md:35` (row 6 status), `research/NATIVE-AV.md:98-106,259`
  (block-causal + persistence gate), `research/FIRST-MODEL-RECIPE.md:34`
  (store OFF in v1 until a C600-shape smoke passes — this spec is the
  agent-side counterpart of that gate), `src/dormouse_train/model/keystore.py`,
  `src/dormouse_train/model/ivf.py`, `tests/test_keystore_ivf.py`,
  `tools/keystore_niah.py`, `tools/agentic/{tasks,run,protocol}.py`,
  `configs/{keystore_k0,keystore_k1,sft_posttrain_keystore}.toml`.

Confidence: policy-to-primaries mapping 0.85 (primary papers read this
session); local measured facts 0.95 (file:line above); G2 effect size
0.4 (untested on our checkpoint — that is what §5 decides).

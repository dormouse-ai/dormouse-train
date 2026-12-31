# Infinite context: block-sparse attention over a three-tier stream

Date: 2026-12-11. Design plus measurement. No `src/` edits, no commits, no GPU
training. Prototype: `tools/infctx_proto.py`. Numbers tagged MEASURED are from
commands run here or values verified on disk in cited files. Arithmetic from
measured inputs is labelled arithmetic.

## 0. Verdict

**Attention is required, so the design is block-sparse attention, not a gist
plus a search box.** Each GQA layer attends exactly to (a) the last W tokens
and (b) the top-m distant blocks selected by an index over block keys; KDA
state is the gist only for the unselected middle, and an NSA-style compressed
representative per distant block covers the tail. Quality is judged against
full attention output (mass captured and relative output error), per the
owner correction.

Two gates were pre-stated and both fail on the available evidence:

- Needle gate (arm A): IVF recall@5 >= 0.90 at scanned <= 5%. Best miss:
  0.859 at 2.75% scan; 0.902 at 6.07% scan. Narrow fail.
- Ideal-retrieval gate (arm B): mass >= 0.99 AND relerr <= 0.01 at scanned
  <= 10% of past tokens. Zero configs pass. Best mass at <= 10% scan is
  0.359 (tau=64). The measured q/k geometry is diffuse (see section 6);
  whether trained GQA logits are sharp enough is unmeasured because the
  only real q/k file on disk is KDA, not GQA.

The novel conjunction (JEPA latents as index keys, exact chunks as values)
fails at the exact-scan level before IVF enters: mean-pooled cont_v1 hidden
and fresh StepJepaHead slots retrieve the paraphrase target 0/148 times,
with consecutive-chunk cosdist 0.0029. Lexical IDF-weighted hash keys retrieve
512/512 at exact scan. Index keys must be discriminative by construction;
current JEPA latents are not.

**Scoped claim we can honestly make:** "Unbounded-length stream processing at
constant VRAM: KDA state carried across the whole stream, GQA layers attend
an exact 8,192-token window plus IVF-selected distant blocks from an
append-only block index; exact-quality attention beyond the trained
4,096-token range is unverified, because on the real KDA keys available
block-sparse selection captures at most 0.36 of full-attention mass at
<= 10% scan, and the same measurement on trained GQA logits has not been run."

## 1. Measured facts built on (verified on disk)

- Model: 12 layers, pattern kda,kda,gqa tiled, 8 KDA + 4 GQA, d_model 768,
  n_kv_heads 2, head_dim 64 (`configs/train138m.toml:18-28`, MEASURED read).
  191,351,292 params at vocab 32768 (same file header).
- KDA state: per layer [12 heads, 64, 64] fp32 = 196,608 B; 8 layers =
  1,572,864 B = 1.5 MiB, independent of T (`research/NATIVE-MULTIMODAL.md`
  section 5.1, arithmetic from `model/kda.py` shapes; rechecked here).
- GQA KV: 2048 B/token over 4 layers (bf16). Full KV at 4M = 8.19 GB;
  window 8192 ring = 16 MiB (same source, section 5.3).
- IVF on real KDA keys: recall@1 1.000 at 3.79% scan, k=1024, p=64, but
  wall 6.3x slower than exact scan in NumPy (`research/PYRAMID-IVF.md`).
  Same wall caveat reproduced in arm A below.
- JEPA latents near-identical on neighbours: consecutive slot cosdist 0.0131
  on SFT turns, 0.0277 on raw paragraphs, random-pair 0.0749
  (`research/JEPA-PARA-DIAG.md`). Random pairs at 0.0749 means all latents
  sit in one cone (cosine about 0.925). Arm C reproduces this on synthetic
  text at even narrower spread (section 5).

## 2. Architecture: three tiers, attention first

Per token, per layer:

- KDA layers (8): recurrent state updated every token. This is the gist of
  everything, selected or not. Unchanged from today.
- GQA layers (4): exact softmax attention over the union of
  1. local window: last W = 8192 tokens (ring buffer), and
  2. distant blocks: block size B = 64 tokens; top-m blocks by index score,
     attended exactly within block, plus
  3. one compressed representative per non-selected distant block (mean key,
     mean value) in the same softmax (NSA-style tail coverage).

Block index: one pooled key per completed block (mean-pooled and
coordinate-max-pooled key per kv head, per GQA layer). Selection scores
blocks by q dot pooled key. An IVF index over pooled keys (k = 1024
centroids, probe p clusters) prunes the block scan at large T; at 4M tokens
there are 62,500 blocks and scoring all of them costs
62,500 x 128 dims x 4 layers = 32M MACs per query token, so per-token
selection must be amortised (recompute at block boundaries, reuse for the
next 64 tokens) or IVF-pruned. This is a cost, stated, not hidden.

Episodic chunk store (the L3 payload): every completed block also writes its
uint16 token ids to a disk/RAM store. Selected blocks are re-attended from
stored KV (fp8 KV on disk, streamed in) or by re-encoding the stored ids.
JEPA step keys were proposed as a second, semantic index over chunks;
section 5 measures that idea and rejects the current form.

What is written when, what reads it, eviction, gradients:

| tier | written | read by | eviction | gradient path |
|---|---|---|---|---|
| L1 KDA state | every token (recurrence) | every token, all KDA layers | never; reset per document | end-to-end inside a training window; detached carry across windows |
| L2 window KV (8192) | every token (append) | every token, GQA layers | ring buffer, oldest evicted | end-to-end; it is just the training window at inference |
| L3 block index | when a 64-token block completes: pooled keys appended, IVF assignment by nearest centroid (online) | GQA selection at block boundaries, reused within the block | never (append-only); periodic offline rebuild only | none. Keys are always detached (section 7) |
| L3 chunk store | same block completion: uint16 ids (+ fp8 KV spill if enabled) | on selection: block KV fetched to VRAM for exact attention | never; stream is archival | none |

Causality rule: a block enters the index only when its last token has been
processed. A query at position t may select only completed blocks (block end
<= t) plus the current partial block, which is inside the local window by
construction when W >= B. No future key can be selected because it does not
exist in the index yet. Leakage test sketch (not run here; P0 work): run a
stream, flip every token after position t, and assert outputs at positions
<= t are bit-identical; plus a unit assert that max selected block end <= t
for every query. Both are cheap; the second is an invariant in the selection
function.

## 3. Bytes per tier at T = 4M / 16M / 64M (arithmetic)

Constants: B = C = 64 tokens per block/chunk; GQA KV 2048 B/token (bf16,
4 layers); pooled block key = mean+max, 2 kv heads x 64 dims x 2 B x 2
pooled x 4 layers = 2048 B/block (1024 B/block mean-only).

| tier | formula | 4M | 16M | 64M | resident |
|---|---|---:|---:|---:|---|
| L1 KDA state | 8 x 12 x 64 x 64 x 4 B (+49,152 B conv) | 1.5 MiB | 1.5 MiB | 1.5 MiB | VRAM |
| L2 window KV | 8192 x 2048 B | 16 MiB | 16 MiB | 16 MiB | VRAM |
| L3 block index (mean+max) | (T/64) x 2048 B | 122 MiB | 488 MiB | 1,953 MiB | RAM |
| L3 block index (mean only) | (T/64) x 1024 B | 61 MiB | 244 MiB | 977 MiB | RAM |
| L3 JEPA step key, bf16 | (T/64) x 256 B | 15 MiB | 61 MiB | 244 MiB | RAM |
| L3 JEPA step key, int8 | (T/64) x 128 B | 8 MiB | 31 MiB | 122 MiB | RAM |
| L3 chunk text, uint16 ids | 2 B x T | 8 MiB | 31 MiB | 122 MiB | RAM/disk |
| L3 KV on disk, fp8 | 1024 B x T | 3.8 GiB | 15.3 GiB | 61.0 GiB | disk, 0 VRAM |
| full KV comparison, bf16 | 2048 B x T | 7.63 GiB | 30.5 GiB | 122.1 GiB | (rejected) |

Index size at 1M chunks (T = 64M): JEPA keys 244 MiB bf16 or 122 MiB int8;
block index 1,953 MiB mean+max (977 MiB mean-only); IVF centroids at
k=1024, d=128: 256 KiB, negligible; inverted-list ids 4 B/chunk = 4 MiB.
Query cost at 1M chunks, p=64 of 1024 clusters: about 62,500 candidate keys
scanned (6.25% nominal, measured 3.79% on imbalanced real clusters in
PYRAMID-IVF), i.e. about 8M MACs of rescoring per selection round, plus
fetching m selected blocks. Selection is per block boundary, not per token.

Per chunk stored (proposed episodic record): token ids 64 x 2 B = 128 B;
JEPA key 256 B bf16 (2 slots x 64 dims x 2 B) or 128 B int8; block pooled
keys 2048 B (shared with the attention index, counted once); optional fp8
KV 64 x 1024 B = 64 KiB on disk. Total RAM-resident per chunk: about 2.4 KiB
(mean+max index) or 1.4 KiB (mean-only + int8 JEPA).

VRAM at inference, batch 1: weights bf16 runtime about 0.40 GB (export file
about 53.7 MB ternary; working set is the bf16 form unless kernels read
ternary directly, `research/NATIVE-MULTIMODAL.md` sections 5.1 and 6),
L1 1.5 MiB, L2 16 MiB, selected-block workspace at m=128:
128 x 64 x 2048 B = 16 MiB. Total about 0.44 GB of 16 GB. Everything that
grows with T is in RAM/disk.

## 4. Measurement A and C: can step keys find the chunk? (needle test)

Setup (`tools/infctx_proto.py` arm A; all CPU, seeded): stream of
N = 200,000 templated fact sentences, each a unique (entity, number,
attribute) fact; episodes of 25 chunks share two topic words. Queries are
paraphrases from a different template sharing entity and number (attribute
80%, topic 50%). 512 queries.

Arm A keys are a labelled stand-in: mean-pooled seeded random word vectors,
dim 128. Two variants, both reported:

- unweighted (literal mean-pool): exact recall@1 = 0.000, @5 = 0.000.
  Cause measured: 8 template words dominate 3 content words; a same-template
  distractor scores higher than the target. This is a property of naive
  mean-pooling, shown so the IDF fix is not cherry-picking.
- IDF-weighted (template words x0.3, topic x0.5, content x1.0): exact
  recall@1 = 1.000, @5 = 1.000 (512/512). Consecutive-chunk cosdist mean
  0.865, random-pair 0.955: neighbours are closer than chance pairs, as in
  the JEPA failure mode, but the cone is wide (cosine about 0.05 random),
  so content still separates.

IVF (k=1024, reused `tools/pyramid_ivf.py` build/probe logic), IDF keys:

| p | scan | abs recall@1 | abs recall@5 | vs exact@1 | wall |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.14% | 0.439 | 0.439 | 0.439 | 0.08 s |
| 4 | 0.43% | 0.758 | 0.758 | 0.758 | 0.14 s |
| 16 | 1.32% | 0.836 | 0.836 | 0.836 | 0.92 s |
| 32 | 2.75% | 0.859 | 0.859 | 0.859 | 2.84 s |
| 64 | 6.07% | 0.902 | 0.902 | 0.902 | 4.85 s |
| 256 | 26.95% | 0.967 | 0.967 | 0.967 | 14.58 s |

Exact scan wall for the same 512 queries: 1.24 s. IVF is slower than exact
at p >= 16 in this NumPy implementation (gathers vs one GEMM), same caveat
as PYRAMID-IVF. Gate recall@5 >= 0.90 at scan <= 5%: FAIL, narrowly
(0.859 at 2.75%; 0.902 only at 6.07%). Unweighted keys: abs recall 0.000 at
every p, while vs-exact recall reaches 1.000 at p=64: the index works, the
keys do not. That decomposition is the useful output of arm A.

Arm C (backbone, first 6,000 chunks of the same stream; a 20,000-chunk run
was attempted twice and pooled 8,000 chunks before the session deadline at
the measured host rate, so the completed labelled subset is 6,000 chunks,
148 queries with targets inside it): cont_v1 backbone
(`runs/cont_v1_init.pt`, config `step_jepa_b2_arm.toml` with
step_jepa_weight=0, as in `tools/jepa_para_diag.py`), texts packed into
1024-token rows, mean-pooled `model._hidden` per chunk; fresh
`StepJepaHead` (seed 20261211, K=2 x 64) slots on the pooled vectors.
Query paraphrases are the same texts as arm A, pooled in their own stream.

- mean-pooled hidden (768d): exact recall@1 = 0.000, @5 = 0.000.
  Consecutive cosdist mean 0.0029, random-pair 0.0065. All chunk vectors
  are cosine >= 0.993 from each other.
- fresh JEPA slots (128d): exact recall@1 = 0.000, @5 = 0.000.
  Consecutive 0.0029, random 0.0066.
- IVF on both key sets recovers the exact nearest neighbour (vs-exact@1
  0.986 at p=16, 7% scan) and still never the target.

Caveats, stated: the head is fresh (untrained), so this measures init
geometry of the pooled representation, exactly the precondition that failed
for turns in JEPA-SEG-FIX; a JEPA objective trained with in-batch negatives
across chunks could separate steps, but no such training exists in this
stack today, and the paragraph diagnostic on disk (0.0277 vs the 0.04 gate)
points the same way. Query pooling in a separate packed stream also
penalises context-carrying representations; that mismatch is itself part of
the deployment setting for a step index.

Verdict on the novel conjunction: JEPA latents as L3 index keys with exact
chunk text as values is not viable in current form. The values half is fine
(exact text is 128 B/chunk and trivially stored). The keys half needs a
discriminative key: lexical IDF-style keys pass exact retrieval on this
synthetic (1.000) and miss the IVF scan gate narrowly; or step keys trained
contrastively across steps with a separation gate (consecutive cosdist and
random-pair cosdist both reported) before any indexing claim.

## 5. Measurement B: block-sparse attention vs full attention

Protocol: real KDA q/k from `runs/pyramid/qk_262144.pt` (layer 1, head 0,
262,144 tokens, unit-norm rows, verified this session). 256 queries at
positions uniform in [32768, 262144). Full-attention reference is exact
causal softmax over all past keys. Logits are tau x cos(q,k); tau=1 is
literal, tau sweep {1, 4, 16, 64} measures required sharpness. Values:
seeded Gaussian unit rows (stand-in, labelled), plus one sensitivity config
with V = K. B = 64, W = 8192, m in {0, 8, 32, 128} distant blocks.
Selectors: mean-pooled block key, max-pooled block key, oracle maxsim
(block score = max token logit, diagnostic upper bound; its scoring cost is
a full scan), and IVF over mean-pooled block keys (k=256 over 4,096 blocks,
p=64 and p=256). Arms: renormalised sparse softmax, and NSA tail (mean-key/
mean-value representative per non-selected block in the same softmax;
representatives counted in scan). Wall for arm B: 115.5 s total.

Curve, mean selector, renormalised sparse arm (Gaussian V):

| tau | m | mass captured | relerr | scan |
|---:|---:|---:|---:|---:|
| 1 | 0 (window only) | 0.0714 | 4.385 | 7.17% |
| 1 | 8 | 0.0760 | 4.291 | 7.62% |
| 1 | 32 | 0.0898 | 3.896 | 8.95% |
| 1 | 128 | 0.1443 | 3.001 | 14.31% |
| 16 | 32 | 0.0957 | 4.328 | 8.95% |
| 16 | 128 | 0.1736 | 3.157 | 14.31% |
| 64 | 32 | 0.3585 | 1.278 | 8.95% |

Selector comparison at tau=16, m=32, sparse: mean mass 0.0957, maxpool
0.0912, oracle 0.0941, IVF(p=64) 0.0957; relerrs 4.3 to 5.4. The oracle is
no better than mean pooling: when attention is diffuse, block choice barely
matters because every block holds about the same mass. NSA tail at tau=1,
m=32: relerr 3.095 vs sparse 3.896 (helps, nowhere near 0.01). At tau=64
NSA and sparse coincide (1.2778 vs 1.2779): representatives carry no weight
once logits sharpen.

Gate (mass >= 0.99 AND relerr <= 0.01 at scan <= 10%, non-oracle): FAIL,
zero configs. Even the oracle selector at 14.31% scan captures 0.144 mass
at tau=1 (0.167 at tau=16).

Dissociation, both directions:

- Gaussian V: mass fails and relerr fails worse (relerr > 1 means the
  sparse output is farther from full than the zero vector is). Mechanically
  necessary here: with near-uniform weights over about 150k past tokens,
  the full output is the mean of 150k random unit values (tiny norm); a
  renormalised subset mean has norm about sqrt(N/M) times larger. No
  selection rule fixes this; only sharper true attention or value geometry
  correlated with keys does.
- V = K sensitivity (mean selector, NSA arm, tau=16, m=32): mass 0.0957
  (gate fails) but relerr 0.0295 (near the 0.01 bar). When values are the
  keys themselves, subset outputs track the full output despite low mass.
  So mass capture is sufficient, not necessary; output error is the
  operative metric, and it depends on value-key correlation in the trained
  GQA layers, which this file cannot measure (no V, and these are KDA
  projections, not GQA).

Root cause, measured: the extracted q/k rows are unit-norm, logits
tau=1 have std 0.05 to 0.07 over the past, top-64 tokens hold about 0.04%
of softmax mass. Trained GQA layers use unnormalised q/k with scale
d^-0.5 (`src/dormouse_train/model/gqa.py:102,155-161`); their logit spread
is a property of the trained weights and is unmeasured here. The honest
statement is conditional: block-sparse selection is ideal retrieval only
if trained GQA attention is sharp (large logit std) or values are strongly
key-correlated. Extracting real GQA q/k/v from a checkpoint and rerunning
arm B is the decisive next measurement; it needs a forward-hooks pass like
`runs/pyramid/extract.py` but on GQA layers, saving V as well.

This also reframes the PYRAMID-IVF result: IVF recall@1 1.000 at 3.79% scan
is about finding the argmax key, a much weaker requirement than capturing
99% of softmax mass. Both can be true at once, and here both are.

## 6. Training integration sketch

- In training windows (4096) block-sparse attention is dense attention: the
  window covers everything, selection never triggers. No trainer change is
  needed to train L1/L2, and L3 (index, store) has no gradient path at all:
  pooled keys and JEPA/step keys are computed from detached hidden states.
  The JEPA head itself keeps training by its existing auxiliary loss inside
  the window; only its use as a store key is detached.
- Chunk-boundary hook: the model forward already produces per-position
  hidden states; mean/max pooling per 64-token block is a reshape+reduce
  over the window hidden tensor, emitted alongside the loss. In the packed
  pretrain trainer this runs at window end on detached hidden (one pooling
  pass, no extra forward). Store write cadence in training: per window.
  At inference/streaming: per completed block.
- Detached state carry: KDA `state_out` of window t becomes `state0` of
  window t+1, detached at the boundary (the design in
  `research/NATIVE-MULTIMODAL.md` section 5.5; plumbing exists at
  `model/model.py:420-437`). GQA positions restart per window in training.
- Train/generation mismatch (DECISION): inference selection, the 8192
  window (2x the trained 4096 RoPE range), and missing-block attention are
  all unseen in training. Mitigation to evaluate first: random block
  dropout during training. In a 4096 window, drop attention to a random
  subset of distant blocks (mask them, renormalise) with probability
  matched to measured selection miss rates, so the model learns to answer
  with partial distant evidence and with the KDA gist carrying the rest.
  This is a masking change in the GQA forward, no new parameters. It does
  not fix RoPE extrapolation past 4096; that still needs a needle gate at
  distances 4096/8192 on a trained checkpoint.

## 7. Risks

1. Diffuse attention (top risk, measured): if trained GQA logits are as
   flat as the KDA cosines here, no block selection at <= 10% scan is
   ideal, and relerr can exceed 1. The whole L3-as-attention plan then
   rests on the compressed-representative tail and the KDA gist, i.e. the
   "attention required" bar fails in practice. Decisive test: extract real
   GQA q/k/v, rerun arm B.
2. Index staleness: block keys and step keys are functions of the weights.
   After any continued training they address a different geometry. Keys
   must be version-stamped with the checkpoint that produced them; rebuild
   is one re-encode pass over the store (at the quoted 24k to 45k tok/s,
   4M tokens is 89 to 167 s of forward, labelled estimate from
   NATIVE-MULTIMODAL section 5.4) plus IVF refit (26.5 s at 200k chunks
   measured here; about 37 s at 262k keys in PYRAMID-IVF). Cadence:
   rebuild at every checkpoint promotion; never mix key versions in one
   index. During a single inference run the model is frozen, so staleness
   is a non-issue there; it binds only training corpora that pre-index
   text.
3. Retrieval errors compounding: blocks selected at inference are attended
   and their tokens' outputs are generated text, which is then written to
   the store and indexed. A wrong block can thus self-confirm: generated
   tokens echo the wrong evidence and get indexed under it. Mitigation:
   write generated blocks with a provenance flag and lower selection prior,
   or exclude generated text from its own block's key (compute keys from
   inputs only, which the causal rule already enforces for the current
   block).
4. JEPA cone collapse (measured, arms C and JEPA-PARA-DIAG): step keys do
   not separate chunks. Any semantic-step index needs a contrastive
   separation objective and a gate before use.
5. IVF wall time: NumPy IVF at p >= 32 is slower than exact scan at these
   sizes (arm A: 2.84 s vs 1.24 s; PYRAMID-IVF same). Sorted-key layout or
   batched gathers (noted there as not done) are required before claiming
   speed; scanned fraction, not wall, is what passes today.
6. RoPE extrapolation: window 8192 doubles the trained distance range.
   Unverified until a needle gate at 8192 on a trained checkpoint passes
   (NATIVE-MULTIMODAL section 5.3).

## 8. Commands (from `/home/sehaxe/dormouse2/train`, all CPU)

```
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/infctx_proto.py --out /tmp/opencode/infctx_results.json
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/infctx_proto.py --chunks 20000 --queries 512 --backbone-chunks 6000 --skip-attn --out /tmp/opencode/infctx_backbone6k.json
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/infctx_proto.py --chunks 20000 --queries 128 --backbone-chunks 0 --attn-seq 65536 --attn-queries 32
.venv/bin/ruff check tools/infctx_proto.py && .venv/bin/ruff format --check tools/infctx_proto.py
```

The first command (200k chunks, 256 attention queries, 20k backbone subset)
was run as written; arms A and B completed and were written incrementally,
arm C pooled 8,000 of 20,000 chunks before the session deadline at the
measured host rate and was stopped. The second command is the completed
backbone subset (6,000 chunks, chunk pooling 400.8 s, query pooling 7.7 s).
`--backbone-chunks 0` skips arm C. Full JSON results are in the two `--out`
files above (in /tmp, regenerate with the commands).

Limits: one KDA head (head 0, layer 1) for arm B, Gaussian stand-in values
plus one V=K sensitivity config, tau is a diagnostic scaling of cosine
logits not a model parameter, synthetic templated text for arms A/C, fresh
untrained JEPA head in arm C. Nothing here measures trained GQA attention;
that extraction is the blocking follow-up for the ideal-retrieval claim.

# Infinite context v2: LSA semantic cluster tree + MSA2 shared-KV MQA over the KDA/GQA hybrid

Date: 2026-12-13. Design only: no `src/` edits, no training, no GPU run, no commit.
Labels: **PAPER** = fact supplied from LSA (2610.42147, Prefrontal AI + ETH) or MSA2
(2612.07395v1, MiniMax); nothing about the papers is extended beyond those facts.
**MEASURED** = repo anchor (`file:line`). **arithmetic** = computed here from stated
inputs. **DESIGN** = unmeasured proposal, never a result.

## 0. Verdict

**DESIGN: keep the measured hybrid and replace only the long-range half of its
attention layers.** KDA stays the always-on gist (fixed state, every token). The exact
8,192-token window stays GQA. Beyond the window, a learned semantic cluster tree over
detached index keys is descended best-first, and the top-m 64-token blocks are read
through a shared-KV MQA branch: one cached 64-dim vector per block used as both K and V.
That is LSA's "query scores cluster centroids instead of every key" joined to MSA2's
"every query head reads one cached vector", placed where our own measurements leave
room.

The reason to try this at all: every plug-in selector we measured failed for the same
kind of reason, the index was never trained. GQA block-sparse selection: 0/4 layers.
HCA mean-pool on a dense checkpoint: 4/4 fail (relerr 0.69-0.92). CSA indexer zero-shot:
relerr 0.69-0.92. Both papers answer selector quality with a trained index (LSA's D-LSA
distils only small per-layer projections onto a pretrained model; MSA2 calibrates its
index branch against main attention with grouped per-head KL plus an LSE constraint),
and distillation touches no backbone weight, so it is the cheapest falsifier we can run
on 16 GB.

Not claimed here: any paper-scale speedup (LSA's 22.7x/72.4x prefill and 4.6x/42.5x
decode at 10M on GLM-5.3-FLASH and Qwen3.8-27B; MSA2's 4.48x prefill / 8.00x decode
sparse-attention TFLOP/s vs MSA in FP8), any end-to-end needle result, any GPU wall
number. All are PAPER or DESIGN. The acceptance gate is the existing one: needle
>=18/20 @256k and >=16/20 @1M on the corrected harness, <=2 GB state+window+hot index,
plus a wall gate <=1.5x the exact-window arm for this design.

## 1. Problem and target

Measured on the current 191M hybrid (12 layers, pattern kda,kda,gqa tiled, d768,
12 query heads, 2 KV heads, head_dim 64, 8 KDA + 4 GQA; `configs/train138m.toml:18-28`
via `research/INFINITE-CONTEXT.md:45-52`):

| fact | value | source |
|---|---|---|
| KDA fixed state, all 8 layers | 1.5 MiB fp32 + 48 KiB conv, independent of T | `INFINITE-CONTEXT.md:48-50` |
| KDA carries a needle across one seam | **0/40** cross-seam, 0/40 @32k, 0/20 @256k | `NIAH-FIX-RESULTS.md:31-36` via `RESEARCH50-longctx-curriculum.md:22` |
| GQA sharp inside the 1,024 trained window | within-window top-64 mass 0.94-0.98 | `GQA-SHARP.md:22-27,90-95` |
| GQA over a 131k past | top-64 mass 0.46-0.62, participation 255-1,200 (L2/5/8); L11 participation ~1.6 | `GQA-SHARP.md:22-35` |
| block selection = ideal retrieval at <=10% scan | **0/4** layers non-oracle; oracle fails 3/4 | `GQA-SHARP.md:12-18,170-189` |
| plug-in HCA mean-pool | 4/4 fail, relerr 0.69-0.92 | `CONTEXT-CSA-HCA.md:11-21` |
| plug-in CSA indexer, zero-shot | fails, relerr 0.69-0.92; trained-from-scratch never tested | `CONTEXT-CSA-HCA.md:11-21`; `NEXT-MODEL-ARCH-v3.md:289` |
| IVF/KeyStore on CPU | recall@1 1.000 at 3.79% scan, still **6.3x slower** than exact GEMM | `PYRAMID-IVF.md` via `INFINITE-CONTEXT.md:53-55` |

Target, stated as properties of the design:

1. **Unbounded stream, constant VRAM decode.** Resident state independent of T: KDA
   state, the W-token window, the top tree levels, m selected vectors, workspace. The
   append-only block store grows in RAM/disk, not VRAM.
2. **Sublinear per-token attention growth.** Attention MAC per token
   `O(W + H_I c_I f log_f(T/B))` with W fixed, against `O(T)` for full attention. The
   model forward stays linear in T; the attention term is what stops growing linearly.
3. **Exactness where required.** The last W tokens are exact GQA softmax. An optional
   top-r exact re-read of selected blocks from stored token ids (r = 0 by default).
   Everything else is approximate and says so.
4. **A measured error budget on the approximate part.** Captured mass and output relerr
   computed against full attention offline, plus a runtime mass proxy. No claim from the
   proxy alone.
5. **The existing acceptance gates**, unchanged: needle >=18/20 @256k, >=16/20 @1M
   (corrected harness), <=2 GB state+window+hot index, and a wall gate <=1.5x the
   exact-window arm.

Non-targets: no paper-scale claim, no GPU kernel claim, no change to KDA, no
`state_dict` break of the window branch, no claim that a 4M stream has been processed.

## 2. Architecture proposal

### 2.1 Layer roles and pattern

Keep the measured hybrid pattern, `[kda, kda, attn]` tiled: at the 191M shape 8 KDA +
4 attention layers; at the 3B shape (L48 d2048, d_ffn 8192, kv2, `research/STABLE-SCALE.md:58`)
32 KDA + 16 attention layers. KDA layers process every token through their recurrent
state and never select: they are the gist of the whole stream, as today. The attention
layers become **LSMQA** layers (LSA-indexed shared-KV MQA) described below. The exact
window branch is the existing GQA math, so its weights and checkpoint contract survive.

### 2.2 One LSMQA layer: three tiers

Per token t, per attention layer:

- **T0, exact window (GQA).** The last W = 8,192 tokens, n_kv = 2 KV heads, head_dim
  64, RoPE, ordinary causal softmax. This is the only exact part and it reuses the
  current GQA projections. The current partial 64-token block is inside T0 by
  construction (W >= B).
- **T1, selected distant blocks (shared-KV MQA).** Complete 64-token blocks whose end
  is before the window start. Each block contributes one cached vector `s_b`, 64 dims
  bf16, rotary-free, used as **both K and V** of the main branch (MSA2's main-branch
  idea). Every query head reads the same `s_b`; head specificity lives in the query:
  a per-head projection `W_q^s` (64 -> 64) and a learned branch bias `b_h`. m = 32
  blocks by default.
- **T2, optional exact re-read.** The top-r selected blocks are re-encoded from their
  stored uint16 ids and attended exactly (r = 0 by default). This is the "exactness
  where required" escape hatch: an answer span or a verification run can pay one
  64-token forward per block, and no full KV is stored.

T0 and T1 are combined in **one softmax over the union**: window token logits
`q_h.k_i / sqrt(64)` and block logits `(W_q^s q_h).s_b / sqrt(64) + b_h`. One softmax
keeps captured mass well defined for the error accounting in 2.6. The shared vector is
rotary-free by construction (no position is added to it), so its quantization does not
mix rotation (MSA2's stated reason for a rotary-free value); we still keep bf16 until a
quantization error gate passes (section 7).

### 2.3 The index: keys, heads, tree, Ward merge, causal descent

**Index space.** Two small projections per attention layer: `W_q^I: d -> H_I.c_I` and
`W_k^I: d -> H_I.c_I`, with `H_I = 4`, `c_I = 64` at 191M and `H_I = 8`, `c_I = 64`
at 3B (one index head per ~3 query heads at 191M, per ~4 at 3B). An index key is
written per 16-token sub-block from `W_k^I h` pooled over the sub-block, then
compressed 4:1 by Softmax Pool (2.4) into the 64-token leaf key. The query is
`W_q^I h_{n-2}` (2.5).

**Tree.** Append-only, fanout f = 8. Leaves = T/B. A node stores: centroid
(`H_I.c_I` bf16), radius r (fp32, max member distance to centroid), count, `[start,end)`,
level, and a deterministic id. Internal centroid = count-weighted mean of children.
Node bytes = key bytes + 17 B. At f = 8 the tree adds 1/7 of the leaf count as internal
nodes. Top 3 levels (73 nodes, ~38 KiB at 191M) stay in VRAM; leaves stream from RAM.

**Centroid update, Ward merge (LSA Alg.1 policy as supplied).** When a leaf overflows
its f slots, merge the pair minimizing the Ward cost
`dSSE(a,b) = n_a n_b / (n_a + n_b) * ||mu_a - mu_b||^2`, insert the merged node at the
parent, and recurse on overflow. Ties break by `(level, start, id)`. Centroids and
radii are **detached**: the tree structure never receives gradients (the indexer
projections train through the per-key KL, the merge decisions do not). Ward minimises
SSE, not radius, so bound tightness is measured (pruned fraction, node visits), never
assumed. Rebuild on checkpoint promotion (keys are functions of weights); never mix key
versions in one index.

**Descent.** Best-first branch and bound. Node score = `max_h q_h.mu_h` (the Max over
index heads of centroid scores, MSA2's Max-Max shape without the exp). Node bound =
`max_h q_h.mu_h + ||q||_2 * r` by Cauchy-Schwarz, so every member key obeys
`q.k_i <= bound`. Pop the best node, expand f children, prune when `bound <` the
current m-th best leaf score. Beam b = 1 by default, b = 4 optional. Cost per query
per layer = `f * depth * H_I * c_I` MAC, depth = `log_f(T/B)` (4.0 at 256k, 4.6 at
1M, 5.3 at 4M).

**Causality.** A node is scorable only if `node.max_end <= t`; only completed blocks
enter the tree; T1 excludes blocks overlapping T0. The partial current block is
scorable only through T0. Selection is recomputed every 64 tokens and reused inside
the block, so it is stale by at most 64 tokens plus the 2-layer lookahead content
staleness. Training uses the same staleness.

### 2.4 Softmax Pool (4:1)

The four 16-token index keys of a block are pooled with learned weights
`softmax_j(p.k_j / sqrt(c_I))`, probe `p` initialised to the mean calibration query
(as supplied for MSA2). The pooled key is the leaf key. The probe trains under a
window-level KL that **excludes the local block** (it is always exact in T0, so it
would dominate the gradient). Internal nodes use the Ward centroid, not the pool, so
merging stays associative and deterministic.

### 2.5 Two-layer lookahead

The index query at layer n reads `h_{n-2}`: the hidden after layer n-2's attention
sub-layer, before its MLP, detached. This mirrors MSA2 reading the pre-MoE hidden
`X'_{n-2}` so index scoring and KV prefetch overlap the work of the intervening
layers; in our hybrid those two intervening layers are KDA, whose recurrence is
exactly the work to overlap with. The selected block vectors are prefetched during
them. Edge case: for n = 0 and 1 use the embedding output. Train and infer with the
same stale input.

### 2.6 What is exact, what is approximate, and how the error is bounded

- Exact: T0 window, the current partial block, T2 blocks when r > 0.
- Approximate: T1 shared vectors and the index selection that chooses them.

Two error sources, bounded separately.

**Selection error.** Let p be the true softmax over all past tokens, S the attended
token set, M = sum_{i in S} p_i, and `o_S` the renormalised sparse output. Then
`o_full - o_S = (1 - M)(vbar_notS - o_S)`, so
`||o_full - o_S|| <= (1 - M)(max_i ||v_i|| + ||o_S||)`.
This is exact algebra, not a heuristic: low captured mass directly bounds output
error. High mass is sufficient, not necessary (our V=K sensitivity run: mass 0.0957
but relerr 0.0295, `INFINITE-CONTEXT.md:271-277`).

**Representation error.** For a selected block b with renormalised block mass w_b,
the shared vector contributes `sum_b w_b (s_b - vbar_b)`, bounded by
`max_b ||s_b - vbar_b||`. That term is unmeasured for our GQA values and is a named
risk of the one-vector main branch (section 6).

**Runtime proxy.** The union softmax gives a mass estimate `M_hat` over window tokens
and block vectors. `M_hat` is the mass under the model's own scores, not the true p,
so it is a diagnostic only. The offline verifier computes true M and relerr on
held-out streams; gates are set on true values, never on `M_hat`.

### 2.6.1 Defaults

| knob | 191M | 3B | why |
|---|---:|---:|---|
| exact window W | 8,192 | 8,192 | measured ring, 2x trained RoPE range, longctx plan |
| KV block B | 64 | 64 | equals KDA chunk; measured prototype block |
| index sub-block | 16 | 16 | MSA2 fine block, index only |
| pool ratio | 4:1 | 4:1 | MSA2 Softmax Pool |
| tree fanout f | 8 | 8 | depth <= 5.3 at 4M; <= 43 node reads/query |
| index heads H_I | 4 | 8 | ~1 per 3 query heads (191M), per 4 (3B) |
| index dim c_I | 64 | 64 | index key 512 B (191M) / 1,024 B (3B) bf16 |
| selected blocks m | 32 | 32 | 2,048 tokens = 0.8% of 256k past |
| beam b | 1 | 1 | b=4 costs 4x descent, still <1% of window |
| exact re-read r | 0 | 0 | on demand only |
| shared vector | 64 bf16 | 64 bf16 | one vector, K=V, rotary-free |
| index dtype | bf16 | bf16 | fp8 only after an error gate |
| selection cadence | 64 tok | 64 tok | amortise descent |

## 3. Training plan

### 3.1 Stage D0: D-LSA distillation first (only projections train)

Backbone fully frozen: KDA weights, window GQA q/k/v/o, MLP, norms, embeddings, and
the tree. Trainable per attention layer: `W_q^I`, `W_k^I`, the pool probe p, the
per-head shared-branch query projection `W_q^s` and bias `b_h`. Parameter arithmetic:

| shape | trainable per attention layer | attention layers | total | share of model |
|---|---:|---:|---:|---:|
| 191M | 2 x 768 x 256 + 64 + 12 x 64 x 64 + 12 = 442,444 | 4 | 1,769,776 | 0.92% of 191,351,292 |
| 3B | 2 x 2048 x 512 + 64 + 32 x 64 x 64 + 32 = 2,228,320 | 16 | 35,653,120 | 1.25% of 2,855,646,704 |

These are arithmetic estimates; the builder count is P2 work.

Protocol (DESIGN):

- Data: 8 independent 4,096-token windows from `data-pretrain-bound/train.bin`, packed
  into one 32,768-token buffer: 512 leaves, tree depth 3. The teacher is exact full
  attention inside each 4,096 window, where it is available; blocks across windows are
  index-only (no teacher mass), which is exactly the long-range condition.
- Tree rebuilt every 250 steps from the current `W_k^I` keys (detached), so the index
  geometry follows the trained keys without a per-step rebuild. Final tree frozen.
- 500 steps, batch 8 x 4,096 = 16.4M tokens through the frozen backbone. At our
  measured 25.3k tok/s host training rate (`research/SCALING-LADDER.md:13`) that is
  about 11 minutes per layer set, an upper bound with a slow rate; GPU is faster but
  unmeasured. One layer first: L11 (sharp) and L2 (diffuse) separately, then all 4.

Objective. For query t, group g of query heads mapped to index head h(g) (3 heads per
group at 191M, 4 at 3B):

- Teacher block mass `P_g(b)` = sum over the group's query-head softmax masses of
  window tokens in block b, renormalised.
- Student block score `s_h(b)` = max over tokens in b of the index head's raw logit
  `q_h.k_i` (Max-Max, exp-free; at inference the block score is max over h).
- Selected union `S` = top-k teacher blocks ∪ top-k student blocks, k = 64.
- Loss = `sum_g KL(P_g^S || softmax(s_h^S)) + lambda_LSE (LSE_s(S) - LSE_P(S))^2`
  plus `lambda_pool * KL(P_pool || pool weights)` at 4:1, window-level, local block
  excluded. Defaults `lambda_LSE = 0.1`, `lambda_pool = 0.1` (DESIGN).

The KL restricted to S plus the LSE term is MSA2's calibration recipe: matching only
the argmax lets the index learn the ranking while drifting the softmax normaliser,
and the LSE constraint pins the normaliser on the same selected set.

D0 gate: held-out windows, recall@m of true block mass >= 0.95 and captured mass
>= 0.90 at <=10% scan, then the 256k synthetic needle of section 5.

### 3.2 Stage D1: main-branch calibration (still frozen backbone)

Train only the shared-branch head: `W_q^s`, `b_h`, and the value-pool weights, with
the LM loss on 4,096-token windows, 1,000 steps. Gate: held-out BPB change <= 0.01 vs
the window-only model (a degradation gate, not an improvement claim).

### 3.3 Stage N: N-LSA native arm, later

Only after D0/D1 pass. Train with next-token loss alone, clusters in the index's own
learned key space (N-LSA), straight-through top-m selection, m scheduled 8 -> 32 -> 64,
centroids updated online and detached. Budget 100M-500M tokens. Same needle gate.
This is the arm that can discover a better key space than a distilled projection, and
it is also the one our evidence base cannot predict: trained-from-scratch was never
tested.

### 3.4 What stays frozen, in every stage

KDA (all weights and the recurrence), window GQA projections, MLP, norms, embeddings,
tree structure and centroids/radii, the block store of shared vectors, the selection
rule. No stage trains the backbone before the needle gate passes.

## 4. Memory and FLOPs arithmetic

Assumptions (stated, all from repo anchors): bf16 = 2 B, fp8 = 1 B. 191M shape:
4 attention layers, H = 12 query heads, H_kv = 2, d_h = 64. 3B candidate shape:
16 attention layers, H = 32, H_kv = 2, d_h = 64 (`research/STABLE-SCALE.md:58`).
KV per token per layer = 2 x H_kv x d_h x 2 B = 512 B (both shapes, `NEXT-MODEL-ARCH-v3.md:199-205`).
W = 8,192, B = 64, m = 32, f = 8, H_I = 4/8, c_I = 64. Index key 512 B (191M) /
1,024 B (3B) bf16, tree overhead 1/7 of leaves, shared vector 128 B/block. T is decimal
in these tables (256k = 256,000; 4M = 4,000,000), the convention of the byte rows in
`INFINITE-CONTEXT.md:109-125`; the stage gates use power-of-two spans and differ by
<= 5%.

### 4.1 Bytes at 256k / 1M / 4M

191M shape:

| T | full KV, bf16 (rejected) | window KV (VRAM) | KDA state (VRAM) | shared-vector store | index bf16 + tree | index fp8 + tree |
|---:|---:|---:|---:|---:|---:|---:|
| 256k | 524.3 MB | 16.0 MiB | 1.5 MiB | 1.95 MiB | 8.9 MiB | 4.5 MiB |
| 1M | 2.048 GB | 16.0 MiB | 1.5 MiB | 7.63 MiB | 34.9 MiB | 17.4 MiB |
| 4M | 8.192 GB | 16.0 MiB | 1.5 MiB | 30.5 MiB | 139.5 MiB | 69.8 MiB |

3B shape:

| T | full KV, bf16 (rejected) | window KV (VRAM) | KDA state (VRAM) | shared-vector store | index bf16 + tree | index fp8 + tree |
|---:|---:|---:|---:|---:|---:|---:|
| 256k | 2.097 GB | 64.0 MiB | 16.0 MiB | 7.8 MiB | 71.4 MiB | 35.7 MiB |
| 1M | 8.192 GB | 64.0 MiB | 16.0 MiB | 30.5 MiB | 279.0 MiB | 139.5 MiB |
| 4M | 32.77 GB | 64.0 MiB | 16.0 MiB | 122.1 MiB | 1.09 GiB | 558.0 MiB |

Resident VRAM, weights included (bf16): 191M about 0.40 GB (weights 382.7 MB + window
16 MiB + KDA 1.5 MiB + top tree 38 KiB + workspace); 3B about 5.8 GB (weights 5.71 GB
+ 64 MiB + 16 MiB). State+window+hot index alone: 17.6 MiB (191M), 80.1 MiB (3B),
both far under the 2 GB gate; weights are the 3B term that matters, and 5.8 GB fits
16 GB at batch 1.

### 4.2 Attention MAC

Per token per layer: window `2.H.d_h.W`; descent `f.depth.H_I.c_I` (amortised /64);
selected blocks `m.H.d_h`; full attention `2.H.d_h.T`.

| shape | T | window | descent/query/layer | descent amortised | selected | full | full / (ours) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 191M | 256k | 50.33M | 8.2k | 512 | 98.3k | 1.573G | 31x |
| 191M | 1M | 50.33M | 9.5k | 593 | 98.3k | 6.144G | 122x |
| 191M | 4M | 50.33M | 10.9k | 682 | 98.3k | 24.58G | 487x |
| 3B | 256k | 536.9M | 16.3k | 4.1k | 1.048M | 16.78G | 31x |
| 3B | 1M | 536.9M | 19.0k | 4.8k | 1.048M | 65.54G | 122x |
| 3B | 4M | 536.9M | 21.8k | 5.5k | 1.048M | 262.1G | 487x |

(all MAC, per token, summed over attention layers; descent amortised over 64 tokens).
Causal prefill totals are `L.H.d_h.T^2` for full attention against
`2.L.H.d_h.W.T` for ours, a ratio `T/(2W)`: 15.6x at 256k, 61x at 1M, 244x at 4M. At
4M that is 201 TMAC (191M) or 2,147 TMAC (3B) for ours against 49.2 PMAC or 524 PMAC
for full attention. These are attention terms only (no MLP).

Scanned-token fraction `(W + m.B + B.f.depth)/T`: 4.8% at 256k, 1.3% at 1M, 0.32% at
4M, so the <=10% index gate is met by construction; the measured run must reproduce
it.

**MAC is not wall.** Our own IVF measurement had recall 1.000 at 3.79% scan and was
still 6.3x slower than exact GEMM on CPU because of gathers and small matmuls. The
tree descent is pointer-chasing, the block read is a gather, and the shared-vector
matmul is tiny. The wall gate (<=1.5x exact window) is the only speed claim, and it
is unmeasured.

## 5. Cheap decisive experiment #1 (<=2 GPU-h)

**Question:** on one real GQA layer, does a learned cluster index over a tree descend
to the needle block better than the exact window alone, at a scan and wall we can
afford?

Prerequisites and honest scope: `GQA.max_seq` refuses windows longer than the trained
1,024 (`src/dormouse_train/model/gqa.py:146-151`), so the experiment runs offline on
captured per-token q/k/v from `runs/sft_posttrain_full_r2/ckpt.pt` (the GQA-SHARP
protocol; capture `/tmp/opencode/gqa_qkv_131k.pt`, regenerate with
`tools/gqa_sharp_proto.py` if absent). The end-to-end NIAH headline needs the
ring+carry forward, which is P0 debt (`RESEARCH50-longctx-curriculum.md:194-211`); it
is the follow-up gate, not part of the 2-hour run.

Stream and needle: T tokens from `data-pretrain-bound/train.bin`; one 64-token needle
block at depth 0.5. The filler keys are the real captured K; the needle block's keys
are synthetic, a unit vector aligned with the query direction (cosine 0.9) plus small
noise, so the correct block is well defined and the test measures the index and tree,
not the model's semantics. 20 episodes per span, spans 32k/64k/128k/256k, fresh key
per episode. The query is the layer's real captured q at the end position.

Arms:

- **E0 exact-window baseline:** GQA over the last 8,192 tokens only, no index.
- **E1 oracle tree:** real layer K as members, H_I = 4 fixed orthonormal projections,
  BnB descent, m = 32, no training. Isolates tree + bound + causality from learning.
- **E2 distilled indexer:** train only `W_q^I`, `W_k^I`, probe on this layer (500
  steps, section 3.1), then the same needle test. Isolates the D-LSA idea.

Metrics per span: needle-block in top-m (of 20), captured needle mass, scanned-token
fraction, wall, VRAM.

Gates for adopting E2 into the multi-layer D0 (all at 256k):

| gate | bar |
|---|---|
| needle, layer-level synthetic key | >=18/20 |
| needle-block recall@32 | >=19/20 |
| captured needle mass | >=0.90 |
| index scan | <=10% of past tokens (4.8% expected) |
| VRAM (state+window+index workspace) | <=2 GB |
| wall vs E0 | <=1.5x |
| controls | needle deleted <=1/20; shuffled position <=2/20 |
| next gate, end-to-end corrected NIAH | >=18/20 @256k, >=16/20 @1M later |

Command shape (proposed tool, not implemented; DESIGN):

```
CUDA_VISIBLE_DEVICES=0 .venv/bin/python tools/lsa_msa2_proto.py \
  --ckpt runs/sft_posttrain_full_r2/ckpt.pt --layer 11 \
  --stream data-pretrain-bound/train.bin --offset 200000000 \
  --spans 32768,65536,131072,262144 --needles 20 --block 64 \
  --index-heads 4 --fanout 8 --m 32 --window 8192 \
  --distill-steps 500 --out runs/lsa_msa2_proto/exp1.json
```

Budget: 20 x (32k+64k+128k+256k) = 9.6M tokens per arm through the frozen model; at
the measured 25.3k tok/s host rate that is 380 s per arm, so three arms plus
distillation stay under 2 GPU-h even with a pessimistic rate. GPU throughput is
unmeasured and not claimed.

Interpretation: E1 fails -> tree or bound bug, fix against the numpy oracle before
any training. E1 passes and E2 fails -> the indexer, not the tree, is the blocker; go
to N-LSA native or more index heads, do not adopt the distillation path. E2 passes ->
4-layer D0 plus the end-to-end gate. Kill on wall >2x, VRAM >2 GB, recall <16/20, or a
causality failure.

**Decision record after experiments 1-4 (2026-12-13, sections 9-12).** Proven: the
tree descends to the needle block where the exact window alone never reaches it (E0
0/20 vs E1/E2 20/20 at every span), the selected set reproduces exact attention
output at 0.6-2.7% relative error while reading 4.7% of the past at 256k, and the
exact descent is bit-identical under future-token flips and equals exhaustive top-m.
Open: the radius bound prunes 0.0% of nodes (three bound variants, whitening
included), beam search only "prunes" by becoming non-discriminative (negative
controls fire), and captured mass saturates at 0.838 at 256k (m 32 -> 64 buys 0.007),
so index quality - not search or block budget - is the lever; N-LSA native training
(section 3.3) is the next gate.

## 6. Invariants, Lean candidates, external verifier, adoption and kill

### 6.1 Invariants

- **I1 cluster containment:** every leaf belongs to exactly one node per level;
  children intervals partition the parent `[start,end)`; `count = sum children counts`.
- **I2 causal descent:** if a node is scored at query t then `max_end <= t`; every
  selected block has `end <= t`; T1 blocks do not overlap T0.
- **I3 score upper bound:** for every member key k of node n,
  `max_h q_h.k_h <= max_h q_h.mu_h + ||q||.r` (Cauchy-Schwarz, r = max member radius).
- **I4 no false prune:** a node is pruned only when its bound is below the current
  m-th best leaf score; with I3 the returned top-m equals exhaustive top-m, ties by id.
- **I5 determinism:** merge and descent orders are total; same input gives the same
  tree and the same selected set bitwise.
- **I6 no tree gradient:** centroids, radii and merge decisions have no `grad_fn`; the
  indexer projection trains only through the per-key KL, never through the tree.
- **I7 mass monotonicity:** captured mass of the selected set is non-decreasing in m.

### 6.2 Lean candidates

In the style of `research/tsct2/lean/Quant.lean` (the only Lean file in tree today;
none of these is proved):

```
theorem node_bound_sound (q : Vec) (n : Node) (k : Vec) (hk : k ∈ n.keys) :
  dot q k ≤ max_h (dot q_h n.centroid_h) + norm q * n.radius

theorem bnb_topk_exact (q : Vec) (t : Tree) (m : Nat)
  (h : ∀ n, pruned n → n.bound q < kth_best q m) :
  select q t m = exhaustive q t m

theorem causal_selection (t : Nat) (b : Block) (hb : b ∈ select_at t) :
  b.end ≤ t

theorem children_partition (n : Node) :
  (∀ c1 c2, c1 ∈ n.children → c2 ∈ n.children → c1 ≠ c2 →
    disjoint c1.interval c2.interval) ∧
  (⋃ c ∈ n.children, c.interval) = n.interval
```

### 6.3 External verifier (numpy oracle, CPU)

- **Tree descent oracle:** random trees (uniform, clustered, collinear keys), brute
  force all leaves, compare top-m against BnB with ties; assert no true top-m member
  was ever pruned (tests I3/I4 directly).
- **recall@k vs exhaustive:** on the captured real layer q/k, needle block recall and
  captured mass against the exhaustive selector at the same m.
- **Causality:** run a stream, flip every token after t, assert the selected set at t
  and the layer output at positions <= t are bit-identical (tests I2).
- **Ward merge:** brute-force minimal-pair check on small key sets; determinism across
  runs and thread counts (tests I5).
- **Pool:** pooled key against the explicit softmax formula; local block excluded from
  the KL.

### 6.4 Adoption gate

Adopt into the v3 long-context config only if: Exp-1 E2 passes at 256k, 4-layer D0
passes the within-window mass gate, and the end-to-end corrected NIAH is >=18/20
@256k with <=2 GB state+window+hot index and <=1.5x the exact-window wall. 1M is the
next gate (>=16/20). Until then it is a design, not a mechanism in the model.

### 6.5 Kill criteria

0/4 layers at 256k; recall <0.8 at <=10% scan; wall >2x exact window; VRAM >2 GB;
causality bit-identity fails; tree rebuild nondeterministic; shared-vector value
error giving relerr >0.1 on the needle query.

## 7. What we reject from LSA and MSA2, and why

| paper element | why not here | what we do instead |
|---|---|---|
| MSA2 FP8 main branch / FP8 KV (safe because the value is rotary-free) | our sm120 is an nvfp4 reality, and fp8 storage error is unmeasured (`NEXT-MODEL-ARCH-v3.md:221-227`); MSA2's TFLOP/s numbers are datacenter-hardware claims | bf16 ledger; nvfp4/fp8 only after a measured relerr gate on the shared vectors |
| MSA2 Q-outer kernel, 4.48x prefill / 8.00x decode TFLOP/s vs MSA | kernels target datacenter parts (H200/B300 class), not sm120 with 16 GB and 2 dev GPUs | plain gather + batched matmul first; the <=1.5x wall gate decides whether a kernel is worth writing |
| MSA2's all-128-head shared-KV MQA with head_dim 256 | breaks our `state_dict` contract (n_kv = 2, d_h = 64) and quadruples KV bytes per token | shared-KV only in the new T1 branch at d_h = 64; the exact window stays GQA |
| MSA2's 16-token KV blocks | 4x leaf count and metadata; our measured selector worked over 64-token blocks and the KDA chunk is 64 | 16 only as the index sub-block, 64 for KV |
| MSA2's "no softmax/LSE at inference" as a correctness claim | unnormalised scores rank but do not give mass | keep exp-free Max-Max for index scores; the main branch normalises over the union |
| LSA flat search | O(T) per query, the thing we are removing | tree descent only |
| LSA's 10M-token GLM-5.3-FLASH / Qwen3.8-27B numbers (22.7x/72.4x prefill, 4.6x/42.5x decode; RULER/PaperTrail parity) and N-LSA's 128k val-loss parity (1.085 vs full 1.085; PISA 1.100, NSA 1.117, SWA 1.154; 1.6x training speedup/layer) | paper-reported at scales and hardware we cannot reproduce | cite as motivation only; our gate is the 256k needle |
| N-LSA ("next-token loss alone") as the first step | our zero-shot indexers failed (HCA 4/4, CSA relerr 0.69-0.92), so the cheapest falsifier is distillation of small projections | D-LSA first, N-LSA later (section 3.3) |
| MSA2's every-attention-layer deployment | our stack is 1/3 attention; KDA processes every token and is not replaced | KDA stays the gist, LSMQA replaces only the long-range half |
| MSA2's 4x per-token per-layer KV reduction vs M3 | their accounting, not ours | we report our own bytes per token (section 4) |
| full KV offload in decode | we do not store full KV at all | T2 recomputes exact blocks from uint16 ids on demand |
| MSA2's stated limit: fixed-window index compression is position-sensitive for single-token keys | real risk for us too: the leaf key pools a window | content-adaptive Softmax Pool + Ward centroids, plus a pre-registered periodic-offset needle test, not an assumption of safety |

## 8. Limits

This is one design document: no code, no GPU run, no commit. Every wall, speedup and
paper-scale number is DESIGN or PAPER, never ours. The only evidence that a trained
index can beat our measured 0/4 is the papers' own trained-index results; our own
trained-index evidence is exactly what experiment #1 would produce. The least
supported piece is the shared K=V vector (our V=K sensitivity hint is on KDA
projections, not GQA values). The exact window still dominates MAC at every span
listed, so this design buys context reach, not attention speed at 8k. RoPE past the
trained 1,024 remains counterfactual (tiled/global), as in `GQA-SHARP.md`. The 3B
rows are a candidate shape, not a built model.


## 9. Experiment #1 results (MEASURED, 2026-12-13)

`tools/lsa_msa2_proto.py`, artifacts `runs/lsa_msa2/exp1.{json,md}`. L11 of
`runs/sft_posttrain_full_r2/ckpt.pt` (step 3584) over 262,144 tokens of
`data-pretrain-bound/train.bin@200000000`, captured in 1,024-token windows through a
`GQA._project` hook (re-rotation maxdiff 0.0). GPU 1 (verified free, 27 MiB used) ran
the capture and the 500-step distillation; the arm wall ran on CPU, 4 threads
(load 12.8 < 60, no LSMQA kernel exists so the wall gate needs one device).
20 episodes per span, m=32, B=64, W=8,192, H_I=4, c_I=64, f=8, needle at depth 0.5.

| span | needle recall@32 E0 / E1 / E2 | needle mass E1=E2 | scan (doc formula) | scan (measured) | wall vs E0, per query / @64-tok cadence |
|---:|---|---:|---:|---:|---|
| 32k | 0/20 / 20/20 / 20/20 | 0.940 | 35.9% | 31.7% | 1.42 / 1.01 |
| 64k | 0/20 / 20/20 / 20/20 | 0.994 | 18.8% | 16.1% | 1.84 / 1.01 |
| 128k | 0/20 / 20/20 / 20/20 | 0.978 | 9.4% | 8.4% | 2.55 / 1.02 |
| 256k | 0/20 / 20/20 / 20/20 | 0.823 | 4.7% | 4.5% | 3.48 (E1), 3.62 (E2) / 1.04 |

Gates at 256k, E2 (E1 identical): needle >=18/20 PASS (20/20); recall@32 >=19/20
PASS; captured needle mass >=0.90 PASS as captured-block mass (the block is atomic,
20/20 captured), FAIL on absolute mass (0.823); index scan <=10% PASS (4.7%,
window-dominated); VRAM <=2 GB PASS (0.016 GiB peak, cuda); wall <=1.5x E0 FAIL
per query (3.62x), PASS at the design's 64-token selection cadence (1.04x);
needle deleted <=1/20 PASS (0/20); shuffled position <=2/20 PASS (0/20, query taken
from another position); causality bit-identity PASS (selected set, probabilities and
output equal after flipping every token after t, 32 blocks); I4 BnB = exhaustive
top-m, 0 mismatches in 160 descents. Kill lines: recall <16/20 no, causality no,
wall >2x only per query (3.62x), not at the design cadence (1.04x).
**Verdict: HOLD** - every gate but the per-query wall passes; E0 0/20 vs E1/E2 20/20
answers the stated question (the tree descends to the needle block where the exact
window alone never reaches it), E2 gives no gain over E1, and the bound is the open
problem.

Findings:

1. **The needle test does not discriminate E1 from E2.** Both are 20/20 with the same
   needle mass at every span; the needle is rank 0 under both indexers. The test
   measures tree + bound + causality, which is E1's stated purpose, but not the
   distillation idea.
2. **The Cauchy-Schwarz radius bound prunes nothing.** Nodes visited = every node of
   the tree at every span (439 at 32k, 4,535 at 256k per query; 0% pruned). At 32k,
   leaf radius median 81.6, root 192, ||q|| 53 and block scores ~478, so the bound
   slack (~10^4) exceeds the score spread (~10^2) by two orders. The descent is a
   linear scan over T/B blocks per query, which is the flat search the tree exists to
   remove. A tighter bound (per-head radii, or bounding in a whitened space) is the
   single change that would matter.
3. **Wall.** The vectorised descent costs 0.8 ms at 32k and 3.9 ms at 256k per query
   against 1.5-2.1 ms of window SDPA. At the design's 64-token selection cadence the
   index adds 1-4%.
4. **Needle mass dilutes with span** (0.940, 0.994, 0.978, 0.823) because the needle
   norm is fixed at the median key norm while competitors grow with T; at 256k the
   block is below the 0.90 bar even when selected.
5. Distillation converges (500 steps, loss 3714.0 -> 27.4, 36.5 s on GPU 1).

Recorded deviations from the section text, all forced by measurement:
- The needle is a unit *direction* at cosine 0.9 scaled to the median block-mean key
  norm. A literal unit needle ranks last among L11 keys whose block means have norm
  ~75 (measured), which would make the needle vacuous.
- The tree is a balanced fanout-8 grouping in stream order. The documented Ward
  overflow policy collapses to a nearly binary tree (761 nodes for 384 leaves),
  contradicting this document's own fanout-8 / depth-4 cost model.
- "Shuffled position" is implemented as the query taken from another position; the
  document does not define it.
- The captured needle mass gate is reported both as captured-block mass and as the
  absolute needle mass, since the two readings disagree at 256k.


## 10. Experiment #2 results (MEASURED, 2026-12-13)

Same tool (`tools/lsa_msa2_proto.py`), artifacts `runs/lsa_msa2/exp2.{json,md}`, same
L11 checkpoint, stream slice and 262k capture (a second capture adds the block-start
query positions), 20 episodes, m=32. E2 is regenerated by the same seeded 500-step
distillation because experiment 1 did not persist `W_q^I`/`W_k^I` (loss 3824.5 -> 31.1).
GPU 1 (free, 27 MiB) ran capture and distillation; the arm wall ran on CPU, 4 threads.
This addendum attacks the three HOLD reasons of section 9.

| span | recall E0 / E1 / E2 (cadence) | needle mass full / selected | output relerr E0 / E1 (E2) | wall vs E0 per query / cadence |
|---:|---|---:|---:|---:|
| 32k | 0/20 / 20/20 / 20/20 (20) | 0.940 / 0.954 | 0.387 / 0.006 | 1.70 / 1.01 |
| 64k | 0/20 / 20/20 / 20/20 (20) | 0.994 / 1.000 | 0.416 / 0.014 | 2.13 / 1.02 |
| 128k | 0/20 / 20/20 / 20/20 (20) | 0.978 / 0.998 | 0.429 / 0.012 | 2.93 / 1.03 |
| 256k | 0/20 / 20/20 / 20/20 (20) | 0.823 / 0.885 (E1), 0.909 (E2) | 0.219 / 0.025 (0.027) | 5.38 / 1.05 |

1. **Tighter bound: no.** Three bounds, all sound, all measured at 256k: per-head token
   radius `max_h (q_h.mu_h + ||q_h|| r_h)`, the section 2.3 global form
   `max_h q_h.mu_h + ||q|| max_h r_h`, and a selection-space radius that bounds only
   descendant leaf centroids (leaf radius 0). Prune fraction is **0.0% at every level
   for all three** (and at every span). The gate (>=50%) fails. The slack is structural:
   node radii stay O(10-100) while `||q|| r` exceeds the leaf-score spread by ~2 orders,
   so no radius-based bound can prune this geometry; a different search (whitened index
   space, beam with a learned bound) is needed, not a tighter radius.
2. **End-to-end output: yes.** Relative L2 output error of the selected set against
   exact causal attention over all 262k tokens is 0.58% / 1.38% / 1.23% / 2.49% (E1) and
   2.74% (E2) at 32k / 64k / 128k / 256k, all under the pre-registered 5% gate; the
   exact-window arm E0 is 21.9-42.9% off. Needle mass inside the selected set is
   0.954 / 1.000 / 0.998 / 0.885-0.909: the >=0.95 gate passes to 128k and fails at 256k.
   The selection keeps almost all of the output while reading 4.7% of the past.
3. **Cadence: at the design cadence, yes; per query, no.** One selection per 64 tokens
   gives 1.01-1.05x E0 at every span (gate <=1.5x passes) with needle recall 20/20 at
   cadence (stale by 63 tokens). Per query the ratio is 1.70x at 32k and 5.51x at 256k,
   above the 2x kill line at 128k+; the descent still visits every node, so this is the
   same no-pruning fact as (1).

Gates at 256k, E2: prune >=50% FAIL (0%); zero recall loss vs exhaustive PASS (0
mismatches, 20/20); output relerr <=5% PASS (2.74%); needle mass in selected set >=0.95
FAIL (0.909); cadence wall <=1.5x PASS (1.03x); cadence recall >=18/20 PASS; per-query
wall <=1.5x FAIL (5.51x); scan <=10% PASS (4.7%); VRAM <=2 GB PASS (0.016 GiB);
needle-deleted PASS (0/20); shuffled position PASS (0/20); causality bit-identity PASS.
Kill lines: recall <16/20 no, causality no, wall >2x only per query.
**Verdict: HOLD.** The selection quality is good (2.7% output error at 4.7% scan) and the
cadence wall is fine, but the bound prunes nothing, so the tree does not beat a linear
scan per query. Iterating again is justified only with a different search; closing the
design on pruning alone would discard a selection that works.


## 11. Experiment #3 results (MEASURED, 2026-12-13)

Same tool, artifacts `runs/lsa_msa2/exp3.{json,md}`, 256k span only, 20 episodes,
same capture and L11 checkpoint, arm wall on CPU 4 threads, capture/distill on free
GPU 1. Indexer is E1 (fixed orthonormal projections): E2's `W_q^I`/`W_k^I` are still
not persisted, so nothing to reuse. V1/V3 use a fanout-4 tree on the same index keys
(the documented tree is fanout 8); V2 whitens the 256-dim index key space with the
empirical covariance of the captured leaf index keys and shrinkage lambda = 0.1 and
descends the same per-head bound there.

| variant | nodes visited | recall@32 | needle mass in set | output relerr | cadence wall | controls deleted / shuffled |
|---|---:|---:|---:|---:|---:|---|
| V1 beam b=2 | 0.53% | 0/20 | - | 0.219 | 1.004 | 0/20 / 0/20 |
| V1 beam b=4 | 1.64% | 20/20 | 0.908 | 0.0273 | 1.009 | **20/20 / 20/20** |
| V1 beam b=8 | 1.77% | 20/20 | 0.908 | 0.0271 | 1.010 | **20/20 / 14/20** |
| V2 whitened exact | 100% | 20/20 | 0.909 | 0.0273 | 1.062 | 0/20 / 0/20 |
| V3 beam4 + exact re-rank (128-leaf pool) | 1.64% | 20/20 | 0.908 | 0.0273 | 1.016 | **20/20 / 20/20** |

1. **V1 beam.** b=4 and b=8 meet the numeric gate (visited <=50%, recall >=18/20,
   mass >=0.90, relerr <=5%) with 1.6-1.8% of nodes visited, but their controls fail:
   the needle block is selected 20/20 with the needle deleted and 20/20 (b=4) or 14/20
   (b=8) with the query shuffled. The beam is narrow enough that it returns nearly every
   leaf it visits, so its recall is vacuous - it is not evidence of finding the needle.
   b=2 visits 0.53% and misses the needle entirely (0/20).
2. **V2 whitening.** No pruning gain: 100% of nodes visited (prune fraction 0.0%),
   same recall/mass/relerr as the exact E1 descent. Whitening does not tighten the
   radius bound on this layer.
3. **V3 re-rank.** A 128-leaf candidate pool re-ranked exactly reproduces V1 b=4
   (same visited, same metrics, same control failure): the pool is already biased to
   the region the beam entered, so exact re-ranking inside it cannot recover.
4. Causality passes for both the exact descent and the beam (fanout 4): selection,
   probabilities and output bit-identical after flipping every token after t.

**Verdict: CLOSE** for the search-tweak direction. No variant reaches <=50% visited
with discriminative recall: whitening prunes nothing, and the beam "prunes" only by
narrowing until the negative controls fire. What remains untried is the index itself
(trained block keys or the N-LSA native objective, section 3.3), not the search over
it.


## 12. Experiment #4 results (MEASURED, 2026-12-13)

Final sweep of the block budget on the sound exact descent (E1 indexer, cadence 64),
256k, 20 episodes, same capture and L11 checkpoint, arm wall CPU 4 threads, GPU 1 free
for capture and distillation. E2's `W_q^I`/`W_k^I` are still not persisted, so the
indexer is E1. Artifacts `runs/lsa_msa2/exp4.{json,md}`.

| m | recall@32 | captured mass M | needle share in set | out relerr | cadence wall | scan |
|---:|---:|---:|---:|---:|---:|---:|
| 32 (baseline) | 20/20 | 0.8302 | 0.8852 | 0.0249 | 1.044 | 4.7% |
| 48 | 20/20 | 0.8369 | 0.8791 | 0.0235 | 1.041 | 5.1% |
| 64 | 20/20 | 0.8376 | 0.8779 | 0.0232 | 1.048 | 5.5% |

No m reaches mass 0.95: the ceiling is 0.8376 at m=64, +0.007 over m=32 for twice the
blocks. The needle is always in the top-32 (its share inside the selected set is
0.88-0.89), so recall is saturated and the missing mass sits elsewhere in the past:
the index ranks the needle but the rest of the probability is spread over blocks the
tree scores low. The exact-window arm E0 captures 0.0 needle mass with 21.9% output
error, so the index is doing real work; it is just not close to capturing 95%.
Controls at the m=32 baseline: needle deleted 0/20, shuffled position 0/20; causality
bit-identity passes.

**Verdict: CLOSE.** Index quality is the lever; N-LSA native training is the next gate.

## 13. Experiment #5 results (MEASURED, 2026-12-16): MSA2-style trained indexer

Decisive probe of the section 12 hypothesis ("index quality is the lever"):
train ONLY indexer parameters on captured L11 q/k/v with exact-attention
far-block-mass supervision, main branch frozen. Tool:
`tools/lsa_msa2_proto.py --msa2idx` (proto only, no `src/` edits, existing
arms untouched). Artifacts: `runs/lsa_msa2/exp_msa2idx.{json,md}`. Cache
reused and verified: `/tmp/opencode/lsa_msa2_qkv_262k_real.pt` (153M,
262,144 tokens, 2 KV heads x 64, 12 query heads, 16,387 captured queries,
verify_maxdiff 0.0). GPU poll at run: 15,627 MiB foreign use on GPU0
(>=2 GiB gate), so training ran on CPU, 4 threads, per spec (stated, not
hidden). Total wall 311.6 s (teacher precompute 29.3 s, training 257.1 s).

**DESIGN pins (fixed before training/eval; in artifacts meta).** Per KV
group g in {0,1}: `iq_g = Wq_g @ qbar_g` (qbar = mean of the group's 6 query
heads), `ik_g(t) = Wk_g @ k_g(t)`, Wq/Wk `[64,64]` no bias, c_I=64. Pool 4:1:
each 4-token group pools to one subkey with weights
`softmax((p_g.ik)/(tau_g*sqrt(64)))`, probe p init 0, logtau init 0, both
trained. Block score = Max-Max over the block's 16 pooled subkeys of
`iq_g.sub` (exp-free) + `log(1+64)` bias (constant on complete blocks).
Selection over far blocks only (end <= `((t+1-8192)//64)*64`): fusion score
= mean_g softmax(s_g), top-32; exact KV read in window + selected.
Loss (one, named): far block-mass cross-entropy
`mean_g CE(P_g^far || softmax(s_g^far))`. AdamW lr 1e-3 cosine to 0, wd
0.01, batch 8, 3000 steps. Init W ~ randn/64 seeded; T1 trained from it,
T0 = same init frozen (0 steps). Split by token offset at 131072: train
queries in [32768, 131072) (pool 6,393, used 2,048 seeded), eval queries
>=258048 (real) and last captured (synthetic); disjoint. Synthetic needle
replicates exp1-4 (20 eps, depth 0.5, cosine 0.9) except the query is the
last captured position 262129 (the real cache has no query at 262143;
forced deviation). Real segments replicate SGF-real exactly (screened 295,
qualifying by top far 64-segment mass >=0.20: 24, all run).

Training curve (batch logs, different queries per log): step 0 loss 6.20,
recall_mass@32 0.461; step 500: 2.92 / 0.873; step 1500: 3.33 / 0.797;
step 3000: 2.92 / 0.866. Final tau [0.78, 0.76], probe norms [1.36, 1.31].

| arm | synth hits/20 | synth deleted | synth captured | synth relerr | synth cad64 | real med captured | real med relerr | real del hits | real cad64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 window-8192 | 0 | - | 0.0000 | 0.4085 | 1.00 | 0.0000 | 0.7497 | - | 1.00 |
| T0 untrained (same init, 0 steps) | 19 | 0 | 0.8941 | 0.0993 | 1.69 | 0.0000 | 0.2482 | 4/24 | 1.82 |
| T1 trained indexer | 20 | 0 | 0.9540 | 0.0606 | 1.47 | 1.0000 | 0.0765 | 0/24 | 2.31 |

T1 real captured: min 0.9988 over the 24 qualifying queries (24/24 >=0.95),
vs T0 median 0.0000 (4/24 >=0.95) and SGF field 0.0044 (section 8). Median
relerr 0.0765 (mean 0.087, range 0.028-0.210): the segment itself is
captured, the residual output error is far mass outside the top-32.
Synthetic captured total mass 0.9540 breaks the exp4 ceiling 0.838 (T0
architecture alone reaches 0.8941; training adds +0.060 and halves relerr).
Controls: synthetic deleted 0/20 both indexer arms (collapse 20/20); real
deleted median ratio 0.0000, hits 0/24 (T1) vs 4/24 (T0, allowed <=1);
causality by construction (far blocks end at or before eff_start <= t).
Wall (CPU 4 threads, arms interleaved per episode/query, gather+manual
grouped-matmul attn vs E0 window slice; absolutes in artifacts): T1
per-query 3.02x synthetic / 3.66x real, cadence-64 1.47x / 2.31x. Measured
while a foreign GPU job held 15.6 GiB (59% GPU at poll), so absolute times
are load-inflated; subkey build (cached index write) 0.04-0.05 s per arm,
reported separately.

Gates @256k: real median captured >=0.95 PASS (1.0000); real median relerr
<=0.05 FAIL (0.0765); synthetic needle >=18/20 PASS (20/20); deleted
collapse >=19/20 PASS (20/20); real deleted <=max(1, 5%) PASS (0/24);
cadence-64 <=1.5x FAIL (max 2.31x real; synthetic 1.47x passes).

**Verdict: TRAINED-INDEXER-DEAD** by the pre-registered mapping (all gates
pass -> PASS; real share/relerr gate fails -> DEAD; else THIN), triggered by
the relerr gate (and wall), NOT by segment capture: the trained indexer
captures the real far segment at median 1.0000 where the untrained control
gets 0.0000 and the SGF field got 0.0044, so the hypothesis "the ceiling was
untrained index quality" is confirmed for segment mass and refuted as a
complete fix: total-output relerr at top-32 still misses 5% (7.65%) and the
CPU cadence wall misses 1.5x on the real arm. The subagent does not waive
or re-map the pinned gates; whether relerr+wall failure reclassifies this
as THIN (segment-mass ceiling broken, output-mass ceiling not) is the
manager's call, as in section 7. No retuning after eval.

Limitations: single layer L11; indexer-only training on a frozen main
branch (not joint end-to-end MSA2 training); no 2-layer lookahead (index
query from same-layer captured q, not h_{n-2}); raw pre-RoPE replay (no
rotary rotations in teacher or indexer, as exp1-4); train/eval queries from
the same 262k stream slice, split by query position; wall under foreign
GPU-job load.

## 14. Follow-up probe results (MEASURED, 2026-12-16): trained-indexer m-sweep + clean wall

Follow-up to section 13: reproduce exp5 training exactly, sweep only the
selection budget m in {32, 64, 128} on the SAME trained indexer, and
remeasure wall honestly (GPU only on a verified-quiet card). Tool:
`tools/lsa_msa2_proto.py --msa2idx2` (proto only, no `src/` edits; exp5
train/eval code reused verbatim, m swept at eval only, no retuning).
Artifacts: `runs/lsa_msa2/exp_msa2idx2.{json,md}`, trained weights
`runs/lsa_msa2/indexer_t1.pt`, GPU poll log
`runs/lsa_msa2/gpu_poll_idx2.log`. Training on CPU, 4 threads (259 s;
GPU0 held 11-15 GiB foreign throughout, per the section 13 rule).

**Reproduction: bit-exact.** Training curve identical to exp5 at every
logged step (step 0 loss 6.2036 / recall@32 0.4611; step 3000 loss
2.9199 / 0.8660), final tau [0.7757, 0.7643] and probe norms
[1.3609, 1.3077] float-identical to exp5. At m=32 the quality metrics
reproduce exp5 exactly (synth captured 0.9540, relerr 0.0606; real
median captured 1.0000 min 0.9988, median relerr 0.0765, deleted 0/24).

| m | synth hits/20 | synth del | synth captured | synth relerr | real med captured | real med relerr | real del |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | 20 | 0 | 0.9540 | 0.0606 | 1.0000 | 0.0765 | 0/24 |
| 64 | 20 | 0 | 0.9550 | 0.0093 | 1.0000 | 0.0498 | 0/24 |
| 128 | 20 | 0 | 0.9593 | 0.0087 | 1.0000 | 0.0387 | 1/24 |

Real captured min is 0.9988 at every m (24/24 >= 0.95). Real relerr
ranges: m=32 0.028-0.210, m=64 0.015-0.108, m=128 0.009-0.118. Controls:
synthetic deleted collapse 20/20 at every m; real deleted hits 0/24
(m=32/64) and 1/24 (m=128, deleted ratio 1.0 on that query; allowed
<=max(1, 5%) = 1). Untrained T0 control unchanged in kind (real median
captured 0.0000, deleted 4/24 at every m). Resident index: 33,620,488
bytes total (pooled subkeys fp32 33,554,432 = 65,536 x 2 x 64 x 4 B +
index params 66,056 B), independent of m.

**Wall: GPU = NOT_RUN-LOAD.** Background poll every 30 s from 02:17:49
(log above, 120 samples planned to ~03:17; 29 samples embedded in the
json snapshot at wall time). Foreign use never dropped below the
500 MiB quiet bar: GPU0 total-used min 1,061 MiB, max 15,870 MiB over
the embedded window; a persistent foreign pid (719 MiB, present in
every sample) plus the foreign training python (11-14 GiB, pid
churning through phases) held the card continuously; foreign at wall
start 14,659 MiB. No GPU timing was taken under load. The decisive
exp1-4-style GPU cadence (per-query read + cadence-64 incl. absorb)
remains unmeasured; the in-tool GPU wall (`idx2_gpu_wall`, quiet-gated
at <500 MiB foreign re-polled per item) is ready to run when a card frees.

CPU-wall (labelled as such; torch 4 threads; same gather+manual-matmul
path as exp5, interleaved arms). Eval-pass cadence-64 (synth/real):
m=32 1.57/1.41, m=64 1.66/2.25, m=128 2.91/2.87. Clean remeasure
(median of 5 interleaved repeats with rotated arm order, read = sel+attn):

| m | read ms/q synth | read ms/q real | cad64 synth | cad64 real |
|---|---:|---:|---:|---:|
| 32 | 10.48 | 11.19 | 2.16 | 2.51 |
| 64 | 12.01 | 11.26 | 2.68 | 2.71 |
| 128 | 13.65 | 13.92 | 3.33 | 3.48 |

Absorb64 on CPU is 0.114 ms; absorb-inclusive cadence is unchanged at
2 dp. Caveat, stated plainly: the CPU was also under foreign load (the
training job). Contiguous E0 window attn stayed ~2.6-3.3 ms in every
pass while gather attn drifted 4.1 -> 5.4 -> 7.7 ms across phases
(memory-bandwidth contention): a same-path micro-benchmark at the end
(E0 2.55 ms vs m=64 gather 6.00 ms median of 20) confirms drift, not a
protocol change. An earlier eval pass (discarded, superseded) read
m=64 cadence 1.46/1.51; every later measurement at the relerr-passing
m values exceeds 1.5x. CPU ratios are therefore evidence of cost under
load, not a clean-machine verdict; the GPU-quiet wall is still owed.

Gates per m (captured >=0.95 AND relerr <=0.05 AND cad64 <=1.5x, cadence
source = labelled CPU-wall remeasure because GPU wall is NOT_RUN):
m=32 relerr FAIL (0.0765), cadence FAIL (2.51); m=64 captured/relerr
PASS (0.0498), cadence FAIL (2.71); m=128 captured/relerr PASS
(0.0387), cadence FAIL (3.48). Controls pass at all m.

**Verdict: PASS-CAPTURE-FAIL-COST.** Relerr passes at m=64 and m=128
(the exp5 top-32 residual was budget, not ceiling), wall fails at
every m on the labelled CPU-wall fallback, and the GPU-quiet wall
that could overturn the cost half was never available to measure.
Limitations as section 13, plus: single-pass CPU wall instability
under foreign load (above); GPU wall NOT_RUN-LOAD with poll log.

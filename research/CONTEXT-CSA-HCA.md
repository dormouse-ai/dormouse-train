# 4M context: CSA/HCA redesign of the GQA layers (DeepSeek V4 principles)

Date: 2026-12-12. Research/design plus CPU measurement. No `src/` edits, no
training, no commit. Prototype: `tools/csa_hca_proto.py`. Numbers tagged
MEASURED come from commands in section 8; arithmetic from stated inputs is
labelled arithmetic; DeepSeek facts are paper-claimed with sources in
section 1; choices we own are labelled DECISION.

## 0. Verdict

**Plug-in mean-pool HCA on the current checkpoint fails the stated gate by a
wide margin on every GQA layer (MEASURED, section 5): pure HCA at compression
128 has output relerr 0.69 to 0.92 (tiled) and 0.21 to 0.91 (global) against
gate relerr <= 0.05.** Even compression 32 fails (relerr 0.71 to 0.91 tiled),
and adding exact windows does not rescue it (best hybrid cell: layer 11 global
win8192 relerr 0.230). This rejects zero-shot compression on a dense-trained
checkpoint. It does not reject DeepSeek-style HCA trained from scratch with a
learned compressor, because that mechanism differs from mean-pooling in four
load-bearing ways (section 5.3). The design below therefore adopts CSA/HCA as
a from-scratch training architecture, not an inference patch, and carries an
explicit re-measurement debt on a compression-trained checkpoint.

Chosen per-layer plan (DECISION, section 2): the 8 KDA layers keep their linear
state. Of the 4 GQA layers, the three diffuse layers (2, 5, 8) become HCA
(m' = 128, dense over all compressed latents) and the sharp layer (11) becomes
CSA (m = 4, lightning-indexer top-k), every GQA layer plus an exact 8192-token
sliding window. Split layers, not an in-layer CSA+HCA hybrid, following
DeepSeek V4's interleaving.

Cost of the plan at T = 4M (arithmetic, DECISION parameters in section 3):
decode attention 398 MFLOP/token with an amortized indexer (0.81% of full
attention's 49.2 GFLOP/token, 3.95x the window-only 100.7 MFLOP/token), or
1.41 GFLOP/token with per-token indexer selection. VRAM stays under ~0.5 GB;
everything that grows with T sits in RAM (CSA plane, 305 MiB fp8 at 4M) or on
optional disk (fp8 full-KV spill 3.81 GiB at 4M, only needed for exact
selected-block re-attention or prefix reuse, not by the compressed design).

## 1. DeepSeek mechanisms, verified from primary sources (paper-claimed)

Sources fetched and read this session: DeepSeek-V4 report, arXiv:2606.19348
(HTML), sections 2.3, 2.3.1 to 2.3.4, 3.5.1, 3.5.2, 4.2.1; DeepSeek-V3.2
report, arXiv:2512.02556, sections 2.1 and 2.1.1. The V4 paper exists, so no
fallback to V3.2-only descriptions was needed for CSA/HCA. Secondary sources
(HF transformers doc, model cards) agree with the numbers below and were used
only as cross-checks.

CSA (V4 sec. 2.3.1, 4.2.1):

- Two learned series per token, per channel: compressed candidates
  `C^a, C^b = H W^{aKV}, H W^{bKV}` and compression weights
  `Z^a, Z^b = H W^{aZ}, H W^{bZ}` (eqs. 9 to 10). Each group of m KV entries
  becomes one entry: weights are softmax over the row of 2m scores
  `[Z^a + B^a; Z^b + B^b]` (learnable slot biases, eq. 11) and the entry is the
  per-channel weighted sum over both streams (eq. 12). Adjacent entries
  overlap by m tokens (2m-token receptive field, m stride), so sequence
  length compresses to 1/m. Production m = 4 (sec. 4.2.1, both Flash and Pro).
- Compressed indexer keys come from the same compression applied to a
  separate indexer series (dim c^I). Indexer queries are low-rank from the
  shared compressed query latent (eqs. 13 to 15). Score per compressed block
  s (only s < floor(t/m), causality): `I_{t,s} = sum_h w^I_{t,h} ReLU(q^I_{t,h}
  . K^IComp_s)` (eq. 16). Top-k entries go to core attention (eq. 17).
  Production: 64 indexer heads x 128 dims, top-k = 512 (Flash) / 1024 (Pro).
- Core attention is shared-KV MQA: each compressed entry (dim c = 512) is
  both key and value for all query heads (eq. 19), with RMSNorm on queries and
  KV entries, partial RoPE on the last 64 dims (inverse RoPE on outputs), a
  learnable per-head attention sink, and a grouped output projection.
- Every CSA/HCA layer also concatenates n_win = 128 uncompressed sliding
  window KV entries into the same softmax (sec. 2.3.3). Exact local detail is
  a branch of the compressed attention, not a separate layer type.

HCA (V4 sec. 2.3.2):

- Same learned weighted-sum compression, single stream (eqs. 20 to 23), but
  no overlap and a much larger rate m' >> m. Production m' = 128. No indexer,
  no selection: every query attends densely to all completed compressed
  entries plus the 128-token window, in the same shared-KV MQA core.

Hybrid schedule (sec. 4.2.1): layers are CSA-only or HCA-only, interleaved
(Flash: 2 sliding-only bootstrap layers, then interleaved CSA/HCA; Pro: 2 HCA
bootstrap layers, then interleaved). No layer runs both branches.

Indexer training (V3.2 sec. 2.1.1, the DSA recipe V4 inherits for its
indexer; V4 sec. 2.3.1 does not restate training): dense warm-up with all
model params frozen, indexer only, loss = KL(dense attention aggregated over
heads and L1-normalized || softmax(index scores)), lr 1e-3, 1000 steps x 16
sequences x 128K tokens = 2.1B tokens. Sparse stage: top-k selection on,
whole model trains on LM loss, indexer keeps training with KL restricted to
the selected set, indexer input detached from the graph. V3.2 used k = 2048
tokens; V4 uses smaller k over compressed entries (512/1024).

Efficiency/storage claims (paper-claimed, sec. 2.3.4, 3.5): mixed storage
(BF16 RoPE dims, FP8 rest, ~half of pure BF16), FP4 indexer compute, FP4
quantization-aware training for the indexer QK path in post-training.
Compressed entries are stored on disk for shared-prefix reuse; SWA entries are
recomputed or checkpointed (sec. 3.5.2). V4-Pro at 1M context: 27% of
V3.2 single-token FLOPs, 10% of its KV cache (abstract, Fig. 1).

What DeepSeek has that we do not: MLA shared latent (one entry is K and V),
a learned per-channel compressor, RMSNorm before core attention, partial
RoPE with output inverse rotation, attention sink, grouped output projection,
and training from scratch with the compressed path in the loop. Section 2
states which of these the adaptation keeps, drops, or defers.

## 2. Per-layer plan for our hybrid (DECISION)

Model constants (MEASURED, `configs/sft_posttrain_full.toml:20-28` and
`research/GQA-SHARP.md` sec. 1): 12 layers kda,kda,gqa tiled; 8 KDA + 4 GQA
(layers 2, 5, 8, 11); d_model 768, 12 query heads, 2 kv heads, head_dim 64,
full-head_dim RoPE, scale d^-0.5 (`src/dormouse_train/model/gqa.py:102`).

| layers | mechanism | block/rate | local branch | rationale |
|---|---|---|---|---|
| 0,1,3,4,6,7,9,10 (8 KDA) | unchanged recurrent state | n/a | n/a | gist of everything; already linear-cost (DECISION: no change) |
| 2, 5, 8 (GQA, diffuse) | HCA dense over compressed latents | m' = 128, non-overlapping learned weighted sum | exact last 8192 tokens | selection cannot capture their mass (oracle fails, GQA-SHARP sec. 0/4: top-64 mass 0.46 to 0.62 at 131k, oracle <= 0.955 even at 36% scan). Dense-over-all-compressed leaves nothing unselected; the error becomes compression error, not selection error |
| 11 (GQA, sharp) | CSA: m = 4 compressed entries + lightning indexer top-k | k = 512 entries (DECISION, = V4-Flash value) | exact last 8192 tokens | extreme sharpness (participation ~1.6, oracle captures 0.997 of mass in 8 exact 64-blocks). The binding problem there was selector quality (mean-pool misses single-token spikes), and a KL-trained ReLU indexer is precisely a learned spike scorer (V3.2 training, sec. 1). Untrained-indexer risk is carried as debt (sec. 7) |

Split layers, not in-layer hybrid (DECISION): V4 interleaves CSA and HCA
across layers and no layer carries both (paper-claimed, sec. 4.2.1). An
in-layer CSA+HCA hybrid would store both compression planes (the CSA plane
dominates bytes, sec. 3) and pay both indexer and dense-compressed costs in
one layer to fix a failure mode (diffuse-mass selection miss) that the
adjacent HCA layers already cover globally. Revisit only if the trained CSA
indexer on layer 11 fails its mass gate on a compression-trained checkpoint.

Adaptations to our GQA (DECISION, each a deviation from V4):

- Separate K and V compressed entries per kv head (2 heads x 64 dims each),
  not one shared MLA latent. Per-token KV bytes are unchanged from today's
  GQA: 512 B/token/layer bf16.
- Compressor: learned per-channel softmax-weighted sum over the block,
  weights from one hidden-state projection Z shared by K and V per kv head,
  plus learnable slot bias B[m', d] (V4 eqs. 20 to 23 shape, our tensors).
  Mean-pooling (what section 5 measures) is the v0 ablation, not the design.
- Indexer for layer 11: H_I = 8 heads, c^I = 64 (DECISION; V4 uses 64 x 128).
  Keys are a separately compressed indexer series, stored fp8. Selection is
  recomputed every 128 tokens and reused inside the chunk (DECISION;
  amortized cost in section 4). Per-token selection stays available as a
  configuration.
- Local branch: our 8192-token exact window (arch v2 D9), not V4's 128.
  At 4M the window is 16 MiB and 100.7 MFLOP/token across 4 GQA layers; it
  also covers the current incomplete compression block, which is how V4 uses
  its window for causality (sec. 2.3.3).
- Deferred (upgrade path, not v1): attention sink, RMSNorm on queries/KV
  entries, grouped output projection, anchor-position RoPE for compressed
  entries with inverse rotation on outputs, MLA shared latent. Each is a
  DeepSeek component whose absence from the section 5 plug-in test is part of
  why that test cannot speak for trained HCA (sec. 5.3).

## 3. Bytes at 4M and 16M (arithmetic; DECISION parameters from section 2)

Constants: T = 4,000,000 / 16,000,000 (decimal M, matching
`research/INFINITE-CONTEXT.md` sec. 3); per-token GQA KV bf16 = 512 B/layer
(2 kv heads x 64 dims x 2 (K+V) x 2 B), 2048 B/token over 4 GQA layers;
fp8 = 256 B/token/layer. All rows below are recomputed by
`tools/csa_hca_proto.py` (`arith()`), so the table regenerates with section 8.

| tier | formula | 4M | 16M | resident |
|---|---|---:|---:|---|
| KDA state, 8 layers | 8 x 12 x 64 x 64 x 4 B | 1.5 MiB | 1.5 MiB | VRAM (INFINITE-CONTEXT sec. 1) |
| SWA window KV, 4 GQA layers bf16 | 8192 x 2048 B | 16 MiB | 16 MiB | VRAM |
| HCA compressed KV, 3 layers bf16 | 3 x (T/128) x 512 B | 45.8 MiB (15.3/layer) | 183.1 MiB (61.0/layer) | VRAM (read densely every token) |
| HCA compressed KV, fp8 variant | half of above | 22.9 MiB | 91.6 MiB | VRAM |
| CSA compressed KV, 1 layer bf16 | (T/4) x 512 B | 488.3 MiB | 1953.1 MiB | RAM, selected entries streamed |
| CSA compressed KV, fp8 variant | half | 244.1 MiB | 976.6 MiB | RAM |
| CSA indexer keys, fp8 c^I=64 | (T/4) x 64 B | 61.0 MiB | 244.1 MiB | RAM (or VRAM; 61 MiB at 4M) |
| CSA selected-entry workspace | 512 x 512 B | 0.25 MiB | 0.25 MiB | VRAM |
| token ids, uint16 | 2 B x T | 7.6 MiB | 30.5 MiB | RAM/disk |
| optional fp8 full-KV spill, 4 layers | 1024 B x T | 3.81 GiB | 15.26 GiB | disk only |

Totals at 4M: VRAM-resident compressed plane (bf16 HCA + SWA + KDA +
workspace) is 63.5 MiB on top of ~0.40 GB bf16 weights (INFINITE-CONTEXT
sec. 3, cited there as measured), so ~0.47 GB of a 16 GB card; making the
CSA indexer keys VRAM-resident adds 61 MiB. RAM grows with T through the CSA
plane only: 305 MiB fp8 (244.1 KV + 61.0 keys) at 4M, 1220.7 MiB at 16M.
The disk spill row is the INFINITE-CONTEXT fp8 tier (1024 B/token over 4
layers); the compressed design does not need it. Keep it only if exact
selected-block re-attention or cross-request prefix reuse is wanted; V4
stores compressed entries on disk for prefix reuse and recomputes SWA
(sec. 3.5.2, paper-claimed), which at our sizes is the 305 MiB CSA plane
plus 45.8 MiB HCA, three orders below the full-KV spill.

Comparison anchors (arithmetic): full bf16 KV at 4M = 7.63 GiB VRAM
(rejected); window-only design (today's D9) = 16 MiB VRAM, 0 RAM growth,
but the middle is carried by KDA gist only.

## 4. Compute per decode token at 4M (arithmetic) and prefill statement

Convention: attention core only, per GQA layer, FLOPs = 2 x (QK MACs + PV
MACs) = 4 x n_keys x 12 q-heads x 64 dims = 3072 x n_keys. Projections,
softmax elementwise ops, and compressor/indexer projection weights are
excluded from core rows and stated separately where they matter. Recomputed
by `arith()` in the prototype.

| design (4 GQA layers) | keys/layer | core FLOPs/token |
|---|---:|---:|
| full attention at 4M | 4,000,000 | 49.15 GFLOP |
| full attention at 16M | 16,000,000 | 196.6 GFLOP |
| window-8192 only | 8,192 | 100.7 MFLOP (0.20% of full at 4M) |
| one HCA layer at 4M | 8192 + 31,250 = 39,442 | 121.2 MFLOP |
| one HCA layer at 16M | 8192 + 125,000 = 133,192 | 409.2 MFLOP |
| CSA layer 11 core at any T | 8192 + 512 = 8,704 | 26.7 MFLOP |
| plan total at 4M (3 HCA + CSA, indexer amortized /128) | | 398 MFLOP (0.81% of full; 3.95x window-only) |
| plan total at 16M (indexer amortized /128) | | 1.29 GFLOP (0.65% of full) |

Indexer cost (layer 11 only): scan FLOPs per selection round =
2 x (T/4 entries) x H_I x c^I. With DECISION H_I = 8, c^I = 64 at 4M:
1.024 GFLOP per round. Per-token selection (V4-faithful) makes the plan
1.41 GFLOP/token at 4M (2.88% of full) and 5.35 GFLOP/token at 16M; reuse
over a 128-token chunk divides it by 128 (8.0 MFLOP/token at 4M, 32.0 at
16M), which is the section 2 DECISION. Note V4's indexer is 64 heads x 128
dims (16x our per-entry cost) run per token in FP4; our smaller indexer is
an unvalidated economy, flagged in section 7.

Compressor cost: pooling already-projected K/V (mean or learned weighted
sum) is O(d) per token per kv head, negligible next to core rows. The
learned Z projection adds d_model x (2 kv x 64) = 98k MACs/token/layer if
computed per token (0.3 MFLOP), also negligible; it is included in training
below, not in decode rows.

Prefill: exact-cost sums over queries, per GQA layer (arithmetic).
Full: 3072 x T^2/2. Window-only: 3072 x T x W. HCA: each query attends
W exact + t/128 compressed, summed = 3072 x (T x W + T^2/256); the distant
part stays quadratic, divided by 128. At T = 4M per HCA layer: full
2.46e16, window-only 1.01e14, HCA 2.93e14 FLOPs (2.91x window-only). CSA
prefill adds one indexer scan per query (or per chunk if amortized):
T x (T/4) entry-scores. Consequence: prefill at 4M is a chunked/streaming
problem under every variant; decode is where the plan wins. No prefill
wall-clock is claimed (CPU prototype, unmeasured kernels).

## 5. Measurement: mean-pool HCA simulation on captured GQA q/k/v

### 5.1 Method (MEASURED protocol)

Capture `/tmp/opencode/gqa_qkv_131k.pt` existed (258 MB, verified): raw
pre-RoPE k and v for 131,072 tokens plus raw q at 256 sampled positions
(98,338 to 131,049), layers 2/5/8/11, from `tools/gqa_sharp_proto.py`
(extraction and re-rotation verification in `research/GQA-SHARP.md` sec. 1).
This run uses stride 2: 128 queries, 12 heads, n = 1536 query-heads per
layer-variant cell. Reference = full causal softmax over all past tokens,
logits `q.k/sqrt(64)` on rotated projections. Both RoPE continuations from
GQA-SHARP (tiled primary, global secondary) are reported separately, never
averaged. HCA simulation per kv head: mean-pool rotated K and V over each
complete C-token block, C in {32, 128, 512}; softmax over compressed logits
`q . K_comp` (no other scaling, no learned calibration). Arms: `pure`
(compressed only; tokens in the incomplete tail block unrepresented),
`win128` and `win8192` (exact tail window of that size, window start aligned
down to the compression boundary, plus all complete compressed blocks before
it, one joint softmax), `win8192_logC` (sensitivity: compressed logits
+log C; a constant shift cancels in the pure arm, so no pure_logC exists).
Metrics: relerr = ||out - out_full|| / ||out_full|| per query head;
overlap ("mass equivalent") = sum_i min(p_i, implied_i) where a compressed
block's weight w_c is spread as w_c/C per token. Identity check: at C = 1
the pure arm reproduces full attention exactly (relerr 0.0, overlap 1.0,
verified on random tensors before the run).

### 5.2 Results (MEASURED)

Pure HCA, relerr / overlap. Gate cell is C = 128.

| layer | tiled C32 | tiled C128 | tiled C512 | global C32 | global C128 | global C512 |
|---:|---|---|---|---|---|---|
| 2 | 0.852 / 0.242 | 0.893 / 0.211 | 0.918 / 0.180 | 0.794 / 0.291 | 0.824 / 0.262 | 0.844 / 0.235 |
| 5 | 0.879 / 0.150 | 0.920 / 0.121 | 0.962 / 0.093 | 0.907 / 0.126 | 0.909 / 0.104 | 0.914 / 0.087 |
| 8 | 0.762 / 0.183 | 0.804 / 0.151 | 0.823 / 0.118 | 0.707 / 0.222 | 0.727 / 0.190 | 0.748 / 0.158 |
| 11 | 0.710 / 0.004 | 0.688 / 0.001 | 0.692 / 0.000 | 0.207 / 0.027 | 0.212 / 0.012 | 0.215 / 0.004 |

Hybrid arms at C = 128, relerr (overlap in JSON):

| layer | tiled win128 | tiled win8192 | tiled win8192_logC | global win128 | global win8192 | global win8192_logC |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1.194 | 0.747 | 0.663 | 1.660 | 1.372 | 0.872 |
| 5 | 1.769 | 0.927 | 0.831 | 2.105 | 1.570 | 1.349 |
| 8 | 1.371 | 0.910 | 0.771 | 1.668 | 1.222 | 0.876 |
| 11 | 0.790 | 0.558 | 0.558 | 0.228 | 0.230 | 0.223 |

Full sweep (all arms, all C, per-head JSON is not kept; layer aggregates in
`/tmp/opencode/csa_hca_results.json`): win8192_logC is the best hybrid arm
almost everywhere and still fails the 0.05 gate by 4x to 27x.

### 5.3 Reading the failure (what it does and does not prove)

Gate verdict: relerr <= 0.05 at compression 128 fails on 4/4 layers under
both continuations, for pure HCA and for every hybrid arm. Three measured
patterns explain the plug-in failure and bound its scope:

1. Compression granularity is not the binding term. C32 to C512 moves pure
   relerr by only 0.03 to 0.08 per layer. Mean-pooling dilutes the hot
   tokens that carry the output (top-64 mass 0.46 to 0.62 on layers 2/5/8,
   ~1.0 on layer 11; GQA-SHARP sec. 2) into block means, and the block logit
   becomes the mean logit, so the softmax cannot find them at any C >= 32
   tested. Layer 11 overlap ~0.001 at C128 tiled is the extreme form.
2. Mixing exact tokens with mean-pooled latents in one softmax is
   scale-broken when neither side is trained for it: win128 is worse than
   pure on layers 2/5/8 (relerr up to 2.105, i.e. farther than the zero
   vector), because unaveraged exact logits have larger spread than
   averaged compressed logits and steal the joint mass. The +log C
   sensitivity arm partially rebalances this and still fails. A trained
   model calibrates this joint scale (shared latent, RMSNorm, sink); a
   plug-in cannot.
3. Scope limits, stated plainly: this checkpoint was trained dense inside
   1024-token windows. It has no learned compressor, no indexer, no sink,
   no shared latent, and its past-1024 geometry is counterfactual under
   both continuations. DeepSeek HCA differs on all of those axes and is
   trained from scratch with compression in the loop (paper-claimed,
   sec. 1). So: plug-in mean-pool HCA (and by extension plug-in CSA with a
   mean selector, already failed in GQA-SHARP) is rejected for this
   checkpoint. Trained HCA/CSA remains a DECISION that must earn its own
   measurement on a compression-trained checkpoint (sec. 7). Anyone quoting
   section 5.2 as evidence against trained HCA is over-reading it; anyone
   quoting V4's benchmark parity as evidence for our untrained variant is
   under-reading the training gap.

## 6. Training integration (design; nothing here is implemented)

Training window note: the redesign target trains in 4096-token windows
(task statement, arch v2). The captured checkpoint's config is seq_len
1024 (MEASURED, `configs/sft_posttrain_full.toml:27`); do not conflate the
two. Inside a 4096 window nothing crosses window boundaries for GQA:
HCA layers see 32 compressed latents per layer, CSA layer 11 sees 1024
compressed entries and keeps top-512. Compression inside the window is
lossy, not dense-equivalent: the bottleneck is the training signal that
teaches the model to put information into latents (and, for CSA, into
indexer-scoreable entries). At inference the same code appends latents
across windows; KDA state carry is unchanged (detached boundary,
INFINITE-CONTEXT sec. 6).

Causality / block finalization: compressed entry b is finalized only when
its last token is processed; query t may attend entry b iff
(b+1) x rate <= t+1 (V4: indexer scores only s < floor(t/m), eq. 16 text;
the 128-token window covers the incomplete current block). Queries inside
their own block never see that block's latent. Invariant to assert in code:
max selected/finalized block end <= t for every query, plus the
flip-future-tokens bit-identity test sketched in INFINITE-CONTEXT sec. 2.

Compressor: learned per-channel softmax-weighted sum (sec. 2 DECISION):
Z projection from hidden (shared for K and V per kv head), slot bias
B[rate, d], softmax over the block's slots per channel, weighted sum.
Start from mean-pool init (zero Z, zero B gives uniform weights = the
section 5 compressor) so v0 and v1 differ only by trained weights. Pooling
operates on already-RoPE-rotated K inside the window in v1 (DECISION,
matching the measurement); rotating the compressed entry at its block-start
anchor with inverse rotation on the output (V4 sec. 2.3.3) is the upgrade
path if within-window needle tests fail on anchor smear.

CSA indexer training (layer 11): follow the V3.2 recipe shape at our scale
(DECISION): joint training with an auxiliary KL loss. The dense teacher
distribution per query is the layer's own dense attention aggregated over
the 6 query heads of each kv group and L1-normalized, computed in-window
and detached; indexer scores are trained with KL(teacher || softmax(I))
over completed entries in the warm-up phase, then KL restricted to the
selected top-k set once selection is on, with indexer input detached
(stop-gradient on hidden into indexer projections) so LM gradients do not
move the indexer and KL gradients do not move the backbone through that
path (paper-claimed structure, V3.2 sec. 2.1.1 eqs. 3 to 4). Cost in a 4096
window: dense teacher probs are one extra dense softmax per CSA layer per
step (the dense attention matrix the sparse forward replaces), acceptable
at this scale; the HCA layers need no teacher.

Graph capture: training-window shapes are static (4096 queries, 32 HCA
latents or 1024 CSA entries, fixed top-k = 512 gather), so pooling and
top-k fit a captured whole-step graph (`dorm train --graph`) with fixed
shapes. At inference decode the entry count grows with T, so selection
cannot live in one captured graph across lengths: DECISION is capture per
entry-count bucket or run selection outside the captured decode graph,
recomputing the top-k per 128-token chunk (sec. 2) and gathering into a
fixed-shape (8192 + 512) attention. Unmeasured; stated as a constraint for
the implementer, not a result.

RoPE range: the 8192 exact window doubles the 4096 training window and is
8x the captured checkpoint's 1024 range. GQA-SHARP's within-window numbers
do not validate distances past the trained range under either continuation.
A needle gate at 4096/8192 on a window-trained checkpoint remains open
(DECISION carries it; unchanged from INFINITE-CONTEXT sec. 7 risk 6).

## 7. Caveats, debts, and next decisive measurements

- One checkpoint, one 131k stream segment, 128 queries (stride 2 of the
  captured 256), 1536 query-heads per cell, no confidence intervals. Gate
  margins are 4x to 18x, so sampling noise cannot flip the verdict; it can
  move the third decimal.
- Both RoPE continuations past 1024 tokens are counterfactual (GQA-SHARP
  sec. 5). The verdict is invariant to the choice.
- Capture is fp16 raw projections; logits and softmax in fp32. The float64
  smoke reproduced to 3 to 4 decimals (max relerr diff < 2e-3 on the
  8-query smoke), so precision is not driving section 5.
- Biggest debt: no compression-trained checkpoint exists, so neither the
  learned compressor (HCA layers) nor the lightning indexer (CSA layer)
  has been measured on our architecture. Next decisive measurement, in
  order: (1) train the layer-11 indexer only, KL warm-up on captured
  tensors in-window style, and re-run the GQA-SHARP oracle-gap question
  with a trained selector; (2) a short run training with mean-pool then
  learned compression in the loop on layers 2/5/8, re-run section 5's
  protocol on the result. Until (2) exists, HCA quality at 4M is a design
  commitment, not a measurement.
- DECISION indexer size (8 x 64) is 16x cheaper per entry than V4's
  (64 x 128) and is unvalidated; if the trained indexer fails its gate,
  scale H_I/c^I before abandoning CSA for layer 11.
- fp8 storage rows assume quantization error is acceptable; unmeasured for
  compressed latents and indexer keys. bf16 rows are the no-assumption
  ledger.

## 8. Commands and artifacts

From `/home/sehaxe/dormouse2/train`, CPU only:

```
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=12 .venv/bin/python tools/csa_hca_proto.py \
  --query-stride 2 --out /tmp/opencode/csa_hca_results.json
.venv/bin/ruff check tools/csa_hca_proto.py && .venv/bin/ruff format --check tools/csa_hca_proto.py
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=12 .venv/bin/python tools/csa_hca_proto.py \
  --max-queries 8 --variants tiled --out /tmp/opencode/csa_hca_smoke.json
```

Full run: exit 0, wall 1072.0 s (128 queries, both variants, 4 layers;
per layer-variant 88 to 156 s). An earlier 256-query run was killed at the
1800 s tool cap after finishing layers 2 and 5-tiled (relerr values within
0.01 of the stride-2 cells where comparable); the stride-2 run is the
reported protocol. Smoke (8 queries, tiled): exit 0, ~22 to 54 s depending
on machine load, used for the float32/float64 equivalence and linter edits.
Identity check before the run: C = 1 pure arm relerr 0.0 / overlap 1.0 and
C = 10 matches a manual implementation exactly (max diff 0.0).

Artifacts: `tools/csa_hca_proto.py` (new), this file (new),
`/tmp/opencode/csa_hca_results.json` (MEASURED results + arith ledger),
`/tmp/opencode/csa_hca_full2.log`, capture `/tmp/opencode/gqa_qkv_131k.pt`
(pre-existing, reused read-only). No `src/` files modified, nothing
committed.

Limits: mean-pool compressor only (learned compressor unmeasured); no
trained indexer exists to test the CSA arm; separate K/V adaptation, not
MLA; indexer size and top-k are DECISION values; prefill and graph-capture
statements are arithmetic/design, not measurements.

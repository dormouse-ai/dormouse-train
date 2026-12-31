# LONGCTX-V3-PROGRAM — 4M context on the 650M v3 model, one RTX 5070 Ti 16 GB

Date: 2026-12-18. Design only: no code edits, no run, no git. Sources are law:
`SPEED-FLOPS-LEDGER-2026-12-18.md` (v3 geometry, rates, peak), `BEST-ARCHITECTURE.md` §1/§5,
`NATIVE-MULTIMODAL.md` §5, `RESEARCH50-longctx-curriculum.md`, `INFINITE-CONTEXT-LSA-MSA2.md`
§0/§4/§13-14, `CONTEXT-CSA-HCA.md`, `SGF-LONGCTX-SPEC.md`, `wt-v3` source.
Tags: **MEASURED** = repo/journal/code fact; **ESTIMATE** = arithmetic here from stated inputs;
**PAPER** = cited primary not reproduced; **DESIGN** = unmeasured proposal.

## 0. Verdict: what "4M context" means in v3

Three tiers, one sentence each:

1. **KDA gist (constant VRAM).** 10 KDA layers, state `[b,20,64,64]` fp32 = **3.125 MiB** + **90 KiB** short-conv
   history (ESTIMATE from MEASURED dims: 10 layers x 20 heads x 64x64 x 4 B; packed 1,536 ch x 3 rows x 2 B).
   Independent of T; carries stream state, **not needles** (MEASURED old engine 0/40 cross-seam, 0/40 @32k, 0/20 @256k).
2. **Exact attention window W = 8,192 tokens (DESIGN, carried from RESEARCH50/NATIVE §5.3).**
   Window KV = 2,560 B/token x 8,192 = **20.0 MiB** (ESTIMATE from MEASURED GQA dims: 5 layers x 2 x 2 kv heads x 64 x 2 B).
   Constant at every T; the only exact-softmax part; W=4,096 fallback is 10.0 MiB (ESTIMATE).
3. **Optional cluster index beyond W (DESIGN).** Learned top-m blocks over detached index keys, read through a
   shared-KV branch (MSA2-style, PAPER arXiv 2612.07395v1; LSA paper 2610.42147). Store grows in RAM, hot levels in VRAM.
   Without it, 4M = 4M-token stream with 8k exact lookup; retrieval >8,192 is unverified/failed.

What breaks vs the old 191M reports: v3 was **trained at 2,048** (MEASURED `train600m_run.toml` seq_len 2048,
pack_docs 4 = 8,192 tok/step), so the trained RoPE range is 0..2,047, not 0..4,095; W=8,192 is **4x** extrapolation,
not 2x. Per the <=2x rule it needs two sub-stages (2048->4096->8192).

## 1. Memory and FLOPs arithmetic (v3: L15, 10 KDA + 5 GQA, d1280, H20, n_kv2, d_h64)

Decimal spans (256k=256,000; 1M=1,000,000; 4M=4,000,000); power-of-two 4M=4,194,304 is +4.9% (DESIGN convention).
Inference, batch 1, forward only:

| T (DESIGN/ESTIMATE) | full KV (rejected) | window W=8192 | KDA state+conv | index 1 layer / 5 layers, bf16+tree | state+window+index (5L) | fwd GFLOP/tok window-only | fwd GFLOP/tok full | prefill s window-only | prefill s full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256k = 256,000 | 0.610 GiB (ESTIMATE) | 20.0 MiB (ESTIMATE) | 3.21 MiB (ESTIMATE) | 2.8 / 13.6 MiB (ESTIMATE) | 36.8 MiB (ESTIMATE) | 1.56 (ESTIMATE) | 4.62 (ESTIMATE) | 4-8 (ESTIMATE) | 12-24 (ESTIMATE) |
| 1M = 1,000,000 | 2.38 GiB (ESTIMATE) | 20.0 MiB (ESTIMATE) | 3.21 MiB (ESTIMATE) | 10.6 / 53.1 MiB (ESTIMATE) | 76.3 MiB (ESTIMATE) | 1.56 (ESTIMATE) | 14.15 (ESTIMATE) | 16-31 (ESTIMATE) | 142-281 (ESTIMATE) |
| 4M = 4,000,000 | 9.54 GiB (ESTIMATE) | 20.0 MiB (ESTIMATE) | 3.21 MiB (ESTIMATE) | 42.5 / 212.5 MiB (ESTIMATE) | 235.7 MiB (ESTIMATE) | 1.56 (ESTIMATE) | 52.55 (ESTIMATE) | 62-124 (ESTIMATE) | 2,100-4,200 (ESTIMATE) |

Inputs: GQA KV = 5 layers x 2(K,V) x 2 kv heads x 64 d_h x 2 B = 2,560 B/token (MEASURED dims);
full KV at 4M = 2,560 x 4,000,000 = 10.24 GB = 9.54 GiB; 4,194,304 tokens = 10.74 GB = 10.0 GiB (ESTIMATE).
Backbone forward = 1.37266 GFLOP/tok at seq 2,048 (MEASURED-derived ledger): 1.3387 projections+FFN+head,
0.0079 KDA recurrence+conv, 0.0262 GQA SDPA (ESTIMATE split).
Window forward attention = 5 layers x 20 heads x 2 x 64 MAC/key x 8,192 keys = 0.1049 GMAC = 0.2097 GFLOP/tok
(ESTIMATE); total window-only = 1.3466 + 0.2097 = 1.556 GFLOP/tok, constant in T (ESTIMATE).
Full attention forward = 12,800 FLOP/token/key x T = 1.28e-5 * T GFLOP/tok for T in tokens
(256k: 3.28; 1M: 12.8; 4M: 51.2; ESTIMATE, added to the 1.3466 backbone term). Prefill seconds at 50.3-100 TFLOP/s effective mixed rate
(MEASURED 50.3 TFLOP/s actual during 0.895 s/step; forward-only assumed up to 2x better, ESTIMATE).
Decode KV read: 20.0 MiB/token windowed vs 9.54 GiB/token full = 488x fewer bytes (ESTIMATE).
Full KV rejected: at training peak (10.07 GiB measured) + 9.54 GiB = 19.6 GiB > 16 GiB (ESTIMATE); even
inference-only it reads 10.7 GB/token (ESTIMATE) and costs 34x window FLOPs at 4M (ESTIMATE).

Optional cluster index bytes (MSA2-style, DESIGN dims pinned from old proto: H_I=4, c_I=64, block 64, tree 1/7,
shared vector 128 B/block): per layer per token = (512+73.1)/64 + 2 = 11.14 B (ESTIMATE; fp8 keys 6.57 B).
5 layers: 55.7 B/token = 13.6 MiB @256k, 53.1 MiB @1M, 212.5 MiB @4M (ESTIMATE); fp8 keys: 8.0/31.4/125.5 MiB.
Single layer (the cheaper placement): 42.5 MiB bf16 @4M (ESTIMATE). FLOPs of the shared-KV read are tiny:
5 layers x (20x64x64 proj + 2x20x64x64 read) = 0.0025 GFLOP/tok forward at m=64 (ESTIMATE); the cost is wall
(gathers/small matmuls), not FLOPs.
Inference weights: 1.21 GiB bf16 dense working set (ESTIMATE 649,638,543 MEASURED params x 2 B); ternary/nvfp4
export smaller (~0.4-0.8 GiB, ESTIMATE). Inference peak fits 16 GB with >10 GiB headroom at 4M, 5-layer index.

Training cost per token (v3, 8,192 tok/step, 0.7946 s/step pre-EMA, 10,310 tok/s, 10.07 GiB peak — MEASURED):

| seq / attention mode | GFLOP/tok actual (fwd+recompute+bwd) | tok/s (ESTIMATE) | GPU-h per 1B tokens (ESTIMATE) | memory (ESTIMATE) |
|---|---:|---:|---:|---:|
| seq 2,048 causal, measured baseline | 5.490 (MEASURED-derived) | 10,310 (MEASURED) | 26.9 (ESTIMATE) | 10.07 GiB peak (MEASURED) |
| seq 8,192 causal single doc (W=8192) | 5.805 (ESTIMATE, +5.7%) | 9,752 | 28.5 | ~10.1 GiB (ESTIMATE) |
| stream, W=8192 steady-state ring | 6.224 (ESTIMATE, +13.4%) | 9,097 | 30.5 | ~10.1 GiB + 20 MiB ring (ESTIMATE) |
| stream, 3 HCA + 1 CSA + 1 GQA at 4M | 8.15 (ESTIMATE, +48% vs 5.49; +31% vs window stream) | ~6,940 | 40.0 | ~10.1 GiB + 46 MiB VRAM, 488 MiB RAM (ESTIMATE) |
| full attention 32k | 7.06 (ESTIMATE, +28.6%) | 8,017 | 34.7 | 25.7 GiB OOM (ESTIMATE) |
| full attention 1M | 56.6 (ESTIMATE, 10.3x) | 999 | 289 | OOM, >600 GiB (ESTIMATE) |
| full attention 4M | 210.2 (ESTIMATE, 38x) | 269 | 1,033 | OOM, >2.5 TiB (ESTIMATE) |

Actual training FLOPs = 4x forward attention (ledger multiplier: fwd + checkpoint recompute + bwd dx/dw).
HCA layer forward at 4M: 4 x 20 x 64 x (8,192 + T/128) FLOP = 0.202 GFLOP/tok/layer (ESTIMATE); 3 HCA +
CSA (top-512) + 1 window GQA = 0.692 GFLOP/tok vs 0.210 window-only (ESTIMATE). At 1M: 0.332 (ESTIMATE).

## 2. Minimal-path training plan and what breaks first

Base: current 650M, 500M-token budget (61,035 steps; 13.5 GPU-h pre-EMA from measured 0.7946 s/step,
~15.1 with EMA, MEASURED-derived). Ramp = 2x doublings, floor 50M tokens/stage (needle-stream budget
12.5*T at 200 needles x 16/stream binds only at 4M: 52.4M; RESEARCH50 rule, DESIGN); extension stages are
fine-tunes (LR 0.3x base cosine to 0.1x, 2% warmup, DESIGN) with >=90% natural LM stream + answer-only
needle episodes. Total post-base = 11 stages (4k,8k,16k,32k,64k,128k,256k,512k,1M,2M,4M) = 552M tokens.
All estimates assume W=8192 kernels at measured MFU and pre-EMA; +0-12% if EMA active.

| milestone | span T | exact W | what changes | added tokens | GPU-h (ESTIMATE) | gate |
|---|---:|---:|---|---:|---:|---|
| C0 (current) | 2,048 | 2,048 (MEASURED config) | shipped 650M base; pack 4 x 2,048 = 8,192 tok/step (MEASURED) | 500M base | 13.5 (MEASURED rate) | 18/20 @2k control |
| C1 | 32,768 | 8,192 | RoPE 2048->4096->8192 (two 2x YaRN-by-parts stages), seq 8192 single-doc, then ring+chunked carry (micro-window 8,192) | 200M (4k,8k,16k,32k) | 5.9 | 18/20 @4k,8k,32k + BPB <=+0.02 |
| C2 | 131,072 | 8,192 | span only (detached KDA + 8,192 KV ring carry) | 100M (64k,128k) | 3.1 | 18/20 @128k |
| C3 | 1,048,576 | 8,192 | span + exact-recall arm (candidate 1 or 2) trained/integrated | 150M (256k,512k,1M) | 4.6 + arm | 18/20 @256k, 16/20 @1M, >8k slice >=14/20 |
| C4 | 4,194,304 | 8,192 | span | 102M (2M,4M) | 3.2 | 16/20 @4M, >8k slice >=14/20 |
| total post-base | 4k..4M | 8,192 | 11 stages | 552M tokens | 16.6 | ~30.3 GPU-h if from-scratch retrain with HCA/CSA included |

Per doubling cost: ~1.53 GPU-h / 50M tokens at stream W=8192; 4k/8k first two stages 1.37/1.42.
From-scratch HCA/CSA route = new 500M-token base (13.5-15.3 GPU-h, compression in loop from step 0) + ladder 16.6.
Index-arm integration: teacher-forced indexer/compressor distill on captured 650M q/k/v <=2 GPU-h (old exp5
ran 257 s CPU on 262k capture, MEASURED) + 20-50M-token main-branch calibration (~1-2 GPU-h).

What breaks first, in order:

1. **RoPE / positions.** `gqa.py:132-136` refuses `seq > max_seq` (MEASURED; `max_seq = config.seq_len = 2048`,
   block.py:235); trained distances are only 0..2,047; 8,192 is 4x. RoPE table itself is 2xT x 32 x 4 B per
   layer = 1.28 GB fp32 for 5 layers at 1M, 5.12 GB at 4M (+bf16 copies) (ESTIMATE) -> a 4M table is a launch
   blocker; rotations must be per-chunk window-relative (DESIGN, NATIVE §5.2). Fix: two YaRN-by-parts ramps
   (s=2) + NTK/PI control; no extrapolation past 2x (DESIGN).
2. **Memory (naive full-seq training).** Measured peak 10.07 GiB at 8,192 tok/step with 4.85 GiB static
   training state (DESIGN/measured brief) leaves ~5.22 GiB dynamic (ESTIMATE). Linear activation scaling:
   16k -> 15.3 GiB (fits barely), 32k -> 25.7 GiB OOM (ESTIMATE). So naive full-seq training dies between
   8k and 32k; chunked micro-window 8,192 + detached carry (KDA state, GQA 8,192 KV ring = 20 MiB) keeps
   ~10.1 GiB flat for any span (DESIGN). Code debt P0: GQA window/ring path + per-chunk RoPE; KDA carry
   (existing `state_out`/`state0` plumbing, MEASURED `model.py`/`kda.py`); a 4M-free needle generator +
   corrected eval inside the training harness; counters (`gqa_window_tokens`, `kda_carry_windows`,
   `rope_extended`, `indexer_selects`) armed from step 0 (DESIGN).
3. **Throughput / FLA carry.** Window W=8192 steady-state adds 13.4% FLOPs (0.90 s/step, ~9,100 tok/s,
   ESTIMATE); flat in T. 4M prefill 62-124 s (ESTIMATE). Caveat (MEASURED code): the FLA fast path is used
   only when `state0 is None` (`kda.py` `_chunkwise`); passing carried state falls back to eager FP32 `_chunks`
   unless the adapter takes `initial_state`. Patch or measure at step 50 (cost unmeasured, ESTIMATE risk).
4. **Capability beyond 8,192.** Even with all of the above flat and in budget, window+KDA alone cannot pass
   >8,192 needles: KDA measured 0/40 cross-seam (MEASURED old engine). Exact recall at 256k/1M/4M requires
   candidate 1 or 2 below; until then only the stream-processing claim is honest.
5. **4M HCA cost** (+31% step FLOPs over window stream at 4M, ESTIMATE) and **index gather wall** (CPU 2.71x under load,
   GPU-quiet owed, MEASURED) are the late throughput risks, not linear-layer cost.

## 3. Pre-registered gates (fixed before any run; no retuning after eval)

**Harness (corrected only).** Stream `[filler..., fact, ..., question]` -> next token is the answer, exact match;
greedy; answer span only; n=20 fresh seeded episodes per span; depths {0.05, 0.50, 0.90} mixed; >=10/20 with
fact-to-query distance > 8,192 tokens; distance buckets <=4k / 4-8k / 8-32k / 32-128k / >128k reported.
The retracted echo harness (answer fed as input; 6/8 with fact deleted) is forbidden (MEASURED retraction).
Controls on the same episodes: fact-deleted <=1/20; fact-shuffled <=2/20. Headline pass + any control fail = FAIL.

| gate | bar | scope |
|---|---|---|
| needle @2k/4k/8k/16k/32k/64k/128k | >=18/20 each (DESIGN, RESEARCH50 verbatim) | every stage |
| needle @256k | >=18/20 + >8,192 slice >=14/20 + BPB <=+0.02 (DESIGN) | C3 |
| needle @512k/1M/2M/4M | >=16/20 + >8,192 slice >=14/20 + BPB <=+0.02 (DESIGN) | C3-C4 |
| BPB guard | fixed 2,048-token heldout BPB delta <=+0.02 vs previous stage (DESIGN) | every stage |
| memory, inference | state+window+hot index <=2.0 GB; peak <=8 GiB (DESIGN; expected 236 MiB state+window+index + ~1.2 GiB weights at 4M, ESTIMATE) | C1-C4 |
| memory, training | peak <=12.0 GiB; abort >14.0 GiB (measured base 10.07 GiB, MEASURED) | every stage |
| throughput, training | pre-EMA >=7,500 tok/s at W=8192 (0.75x measured 10,310, MEASURED baseline; expected 9,100, ESTIMATE); step-50 check, abort/re-plan if missed | every stage |
| throughput, prefill | 4M window-only >=10,000 tok/s (<=400 s; expected 62-124 s, ESTIMATE) | C4 |
| index wall | cadence-64 <=1.5x exact-window arm on GPU-quiet card (foreign use <500 MiB, re-polled; DESIGN gate verbatim); per-query ratio reported, not gated | candidate 1 |

Kill criteria (any triggers closes that line; no post-hoc gate edits):
- S1 (4k/8k): 18/20 @8k fails under both YaRN-by-parts and NTK/PI after 50M tokens, or BPB >+0.02 ->
  exact window capped at 4,096 (10.0 MiB fallback); no W=8,192 claim.
- Any `>8,192` slice <14/20 at C3 with controls passing and no candidate passing its own gate -> drop
  exact-recall-at-256k+ claim; keep window-only stream claim; stop spending on exact recall.
- Candidate 1: quiet-GPU cadence-64 >1.5x at m=64, or real median relerr >0.05, or >8,192 needle slice
  <14/20 at 256k -> close without a new mechanism (kernel/design); m=128 (relerr 0.0387 MEASURED) is not
  a rescue if wall fails; no retuning m after eval (RESEARCH50 rule).
- Candidate 2: compression-in-loop pilot BPB >+0.02 at equal tokens, or needle slice <14/20 at 256k after
  C3 -> close.
- KDA: any gate passed on a KDA-carried needle is VOID (0/40 MEASURED); KDA is gist only.
- Any ceiling/floor breach at step 50 -> one retry with new evidence, then stop and report the blocker.

## 4. Candidate mechanisms for exact recall beyond 8,192 (ranked)

**1. Trained cluster index (linear top-m over detached keys, shared-KV MSA2-style read).** Most evidence,
cheapest. Evidence (all MEASURED old engine/layer 11): trained indexer real captured median 1.0000, min 0.9988
@256k, relerr 0.0498 at m=64; synthetic 20/20, deleted 0/20; m=32 relerr 0.0765 FAIL; m=128 relerr 0.0387;
controls clean; untrained control captured 0.0000. Owed: quiet-GPU wall (CPU cadence-64 2.71x under foreign
load; NOT_RUN-LOAD); single layer only; indexer trained on frozen branch. Placement on 650M: last GQA layer
(index 14, sharp-layer analogy from MEASURED old layer 11), then 5 layers only if wall passes.
Cheap decisive test: run existing `--msa2idx2` quiet-gated GPU wall at m=64 on saved weights
(`runs/lsa_msa2/indexer_t1.pt`, cache `/tmp/opencode/lsa_msa2_qkv_262k_real.pt`): 15-30 min GPU. Then
1-layer 650M adaptation 20-50M tokens (~1-2 GPU-h) + 256k gate. Wall risk is gathers, not FLOPs
(+0.0025 GFLOP/tok forward for 5 layers, ESTIMATE).

**2. From-scratch HCA/CSA GQA replacement layers (V4 principles, PAPER via CONTEXT-CSA-HCA).** Replace 5 GQA
layers: 3 HCA diffuse layers (dense over T/128 learned weighted-sum latents) + 1 CSA top-512 lightning
indexer on the sharp layer + 1 window GQA; all carry the 8,192 exact window; in-loop from step 0 (plug-in
mean-pool MEASURED fail relerr 0.69-0.92; zero-shot indexer same; hence from scratch only).
Memory at 4M: HCA latents 45.8 MiB VRAM + CSA plane 488 MiB RAM + 61 MiB indexer keys, window 20 MiB
(ESTIMATE from MEASURED formulas). Compute at 4M +31% forward FLOPs (2.04 vs 1.56 GFLOP/tok; +0.48
GFLOP/tok over window-only, ESTIMATE: 0.606 HCA + 0.045 CSA + 0.042 window GQA). Cheap decisive test: teacher-forced learned compressor +
indexer projection distill on captured 650M full-attention q/k/v at 256k (<=1 GPU-h capture + 1-2 GPU-h
train; gate captured >=0.95 & relerr <=0.05); if pass, 100M-token from-scratch pilot (~3 GPU-h) with BPB and
needle gates before committing to a 500M-token retrain (13.5-15.3 GPU-h).

**3. Window enlargement 8,192 -> 16,384 -> 32,768 (plain GQA + RoPE s=2 sub-stages).** Cheapest control,
bounded ceiling. Steady-state FLOPs: W=16k adds +28.6% step (7.06 GFLOP/tok, ~8,000 tok/s, ESTIMATE),
W=32k +59% (8.74, ~6,450 tok/s, ESTIMATE); KV 40/80 MiB. W=65,536 adds +120% step (12.1, ~4,700 tok/s)
and old GQA-SHARP measured dilution (diffuse layers top-64 mass 0.46-0.62 @131k, oracle fails 3/4; MEASURED
old engine) -> hard ceiling 32k. Cheap test: one 50M-token stage at 16k (~1.5 GPU-h), 18/20 @16k + BPB guard.
Does not reach 256k; useful as fallback exact range and a clean control for candidates 1-2.

**4. KDA state widening / carry as gist (low rank).** Old 191M: 8 MB state cut loss x2.2 vs x9 (MEASURED
old); cross-seam needle 0/40 (MEASURED old) -> not an exact-recall mechanism. Cheap test only if 1-2 both
fail: 50M-token 2x-state ablation (~1.5 GPU-h), gate cross-seam needle 18/20; expectation low.

**Closed (not candidates; no resurrection without a new mechanism):** SGF field REAL-FIELD-DEAD (MEASURED);
LSA Ward tree bounds prune 0% (MEASURED; use linear top-m, not the tree); plug-in mean-pool HCA/CSA
relerr 0.69-0.92; sparse GQA block selection 0/4 layers non-oracle (oracle fails 3/4); full KV 9.54 GiB
at 4M; KDA needle carry 0/40; dual-bank KV is serving-memory only (BEST-ARCHITECTURE Arm E, DESIGN).

## 5. Honest ledger: measured vs unproven, and the first experiment

MEASURED (this engine): 649,638,543 params; L15 d1280 10 KDA + 5 GQA; seq 2,048 x pack 4 = 8,192 tok/step;
0.7946 s/step, 10,310 tok/s pre-EMA; 0.8938 s/step with EMA; peak 10.07 GiB; 5.490 GFLOP/tok actual
(1.37266 fwd); FLA KDA active by default; GQA max_seq=2,048 refusal; ROPE_BASE 10,000; KDA state fp32
[20,64,64]/layer; state0!=None bypasses FLA fast path; training static 4.85 GiB (DESIGN, brief-supplied).
MEASURED (old 191M engine, not yet reproduced on v3): 0/20 @256k corrected NIAH (6/8 echo retracted);
KDA 0/40 cross-seam; plug-in HCA/CSA 0.69-0.92; GQA-SHARP 0/4 sparse; top-64 mass 0.46-0.62 diffuse,
L11 sharp; trained indexer captured 1.0000/min 0.9988, relerr 0.0498 m=64 synthetic 20/20 deleted 0/20;
CPU wall 2.71x cadence-64 under foreign load; SGF field dead; LSA bounds prune 0%.
UNPROVEN / DESIGN: everything at seq >2,048 on the 650M: window 8,192 needle gate, any RoPE extension,
chunked carry training, indexer on 650M, quiet-GPU wall (owed), index in joint training, HCA/CSA from
scratch at 650M, 4M stream wall, and every 256k/1M/4M retrieval gate. No v3 long-context number exists yet.

First experiment once GPU frees (Phase 0 ends): (a) 15-30 min quiet-card probe: existing `--msa2idx2` GPU
wall at m=64 (resolves the only owed number on candidate 1; requires foreign use <500 MiB); then (b) the
first training run: C1 window extension on the 650M base, 2,048->4,096->8,192, YaRN-by-parts s=2 twice,
seq 4,096 then 8,192 batch 1, 50M tokens each (~2.8 GPU-h total, ESTIMATE), counters armed, gate 18/20 @4k
and @8k + BPB <=+0.02. Reason: every path to 256k/1M/4M sits behind a needle-gated 8,192 exact window,
it is the cheapest stage that can fail early, and the wall probe runs in the same quiet window without
touching the 16 GB card's training budget.

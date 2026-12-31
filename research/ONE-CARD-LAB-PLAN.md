# ONE-CARD-LAB-PLAN: a strong model on one RTX 5070 Ti (16 GB)

Date: 2026-12-18. Read-only analysis; this file is the only artifact written. Tags: MEASURED (local
journal/file/spec), ESTIMATE (arithmetic from measured inputs), DESIGN (proposal, not run).
Inputs read: `train/research/{BEST-ARCHITECTURE,SPEED-100K,BEST-DATA,NEXT-MODEL-DATA,LOOP-PRELUDE-TRAINING-SPEC,BENCHMARKS,BENCH-VERDICT,HARNESS,COMPARE-HARNESS,SPEED-LEVERS-FINAL,SPEED-HONEST,TOKENIZER-64K-DECISION,TOKENIZER-FINALMIX,DATA-FOR-FRIDAY,30-DAYS-BEAT}.md`,
`train/runs`, `wt-phase0-snap/runs/loop_ab`, `wt-v3/configs/train600m_smoke.toml`, `train/tools`,
`app/eval100m/data`, `train/data-pretrain-bound`, disk `/home`. `DAY-PLAN.md` does not exist; nearest
plans (`PLAN-24H.md`, `FRIDAY-SCHEDULE.md`) and inventories (`BEST-DATA.md`, `NEXT-MODEL-DATA.md`,
`BENCHMARKS.md`, `app/eval100m/data`) were used instead.
Managed anchors (brief): 649.6M params, 9,146 tok/s, 0.895 s/step at 8,192 tok/step, peak 10.07 GiB,
static 7 B/param (2 weights + 2 grads + 2 adamw8bit + 1 int8 EMA), peak 16.6 B/param, 483 TF fp4,
90.5 TF bf16, 729 GB/s, 319,775,678 local tokens, 59 GB free.
Host MEASURED (verified 2026-12-18): AMD EPYC 7443, 24 cores / 48 threads (nproc 48), 125 GiB RAM,
106 GiB available, RTX 5070 Ti 16 GB.
## 1. Budget arithmetic

### 1.1 Tokens trainable vs wall clock and speed (8,192 tok/step; P=1 plain)

| speed (tok/s) | tokens/day | 1 day | 7 days | 30 days | note |
|---:|---:|---:|---:|---:|---|
| 10,000 | 0.864B | 0.86B | 6.05B | 25.9B | 650M today ~9.1k MEASURED (brief) |
| 25,000 | 2.160B | 2.16B | 15.1B | 64.8B | 191M clean graph today = 25,340 MEASURED (SPEED-100K) |
| 50,000 | 4.320B | 4.32B | 30.2B | 129.6B | DESIGN target at 650M |
| 100,000 | 8.640B | 8.64B | 60.5B | 259.2B | DESIGN ceiling, see 2.2 |

MEASURED model-specific today: 191M 25,340 tok/s (0.3233 s/step, 3.045 GiB, train138m journal);
400M 19,137 tok/s mean (SPEED-HONEST); 650M 9,146 tok/s (0.895 s/step, 10.07 GiB; arm a journal
median 0.883 s = 9,277 tok/s, 4,000 steps, peak 10.067 GiB). 500M tokens at 650M today =
15.2 h MEASURED arithmetic; 158M tokens at 9,146 = 1 day; 5.53B = 7 days; 23.7B = 30 days.

### 1.2 Memory per size (7 B/p static; peak at 8,192 tok/step, grad checkpoint on)

Static = params x 7 B (2 weight + 2 grad + 2 AdamW8bit + 1 int8 EMA). Peak fit from two measured
points: 191M 1.25 GiB static / 3.045 GiB peak; 650M 4.24 GiB static / 10.07 GiB peak => activation
+ workspace overhead ~9.0-9.4 B/p at 8,192 tok/step (ESTIMATE interpolation).

| params | static GiB | peak GiB (ESTIMATE unless marked) | fits 16 GiB card? |
|---:|---:|---:|---|
| 191M | 1.25 | 3.05 MEASURED | yes, 25,340 tok/s |
| 400M | 2.61 | 6.2 | yes |
| 650M | 4.24 | 10.07 MEASURED | yes, 5.9 GiB headroom |
| 800M | 5.22 | 12.4 | yes, narrow |
| 900M | 5.87 | 14.0 | fits ~15 GiB usable, no eval/disk headroom |
| 960M | 6.26 | 14.9 | ceiling at 8,192 tok/step (~0.96B, brief) |
| 1.0B | 6.52 | 15.5 | above usable (~15 GiB); only at full 16 GiB |
| 1.5B | 9.78 | 23.3 | NO |

Ceiling arithmetic: 16 GiB = 17.18e9 B / 16.65e9 B/param = 1.03B hard; with ~1 GiB runtime
headroom 15 GiB => 0.97B, matching the brief's ~0.96B. Smaller token step (4,096) halves activation
overhead to ~4.5 B/p and lifts the ceiling to ~1.05B at best (ESTIMATE), at a throughput cost; it is
not a path to 1.5B+. Loop variants add 5.2M AttnRes/gate params (+0.08 B/p) and cost P2 x1.533 / P3 x2.067
layer-applications per token (DESIGN, BEST-ARCHITECTURE 1.4). 3B monolith blocked (23.05 GiB states MEASURED).

### 1.3 Size x tokens: what is reachable

Chinchilla (20 tok/param): 191M 3.83B; 400M 8.0B; 650M 13.0B; 900M 18.0B; 1B 20.0B.
"Strong" at 650M-1B needs 10-50B+ tokens (MEASURED BEST-DATA/NEXT-MODEL-DATA; 400M at 1 tok/param
scored 1.366 BPB vs SmolLM2-135M 0.678, see 2.1).

| size | tokens needed (20 tpp) | today 650M rate 9,146 | today 191M rate 25,340 | 25k | 50k | 100k |
|---:|---:|---:|---:|---:|---:|---:|
| 650M | 13.0B | 16.5 d | n/a | 6.0 d | 3.0 d | 1.5 d |
| 900M | 18.0B | n/a (5.9 GiB static, 14 GiB peak) | n/a | 8.3 d | 4.2 d | 2.1 d |
| 1.0B | 20.0B | n/a (15.5 GiB peak, above usable) | n/a | 9.3 d | 4.6 d | 2.3 d |
| 10B tokens at 650M (=15.4 tpp) | 10B | 12.7 d | n/a | 4.6 d | 2.3 d | 1.2 d |

Speed upgrades are the only way to compress a 13-20B-token schedule into <=7 days: 650M/13B needs
>=25k for 6 days, >=50k for 3 days. Today 7 days at 650M yields 5.5B (8.5 tok/param), below
Chinchilla; 30 days yields 23.7B (36 tok/param), enough IF data and disk exist. Disk: 59 GB free,
10B tokens = 20 GB uint16 (fits), 20B = 40 GB (tight with checkpoints), 50B = 100 GB (no).

## 2. Blockers ranked

### 2.1 DATA (rank 1: binds today and for >=30 days)
- Local corpus MEASURED: `train/data-pretrain-bound/train.bin` = 639,551,356 B = 319,775,678 uint16
  tokens = 0.32B; no manifest; `heldout.bin` is 0 bytes. That is 0.49 tok/param at 650M.
- `/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e` is an empty mountpoint (MEASURED 0 files); the 2.0B-token
  hard15 bins and 10.1 GB raw bytes referenced by configs are absent. 0.32B is the whole local supply.
- Evidence data is the wall: 400M ternary model trained 399,998,976 tokens (1.0 tok/param) scored
  held-out BPB 1.3664 +/- 0.0508 (32 windows, 65,504 tok) and 1.1152 vs SmolLM2-135M 0.6781 on the same
  50,000 bytes; ARC-Easy 24.0% vs 25.04% chance; 2/3-digit addition 0/100 (MEASURED BENCHMARKS.md).
- Need: 10-50B+ unique tokens for 650M-1B; 10B = 20 GB bin (18.6 GiB, fits in 106 GiB available RAM);
  raw text 3.64 B/token = 36.4 GB, so raw + bin cannot coexist in 59 GB disk, but 56.4 GB does fit in
  host RAM (53 GiB); stream-delete still needed if keeping everything on disk (DESIGN).
- Encode throughput MEASURED basis: 152,442 tok/s encode, 1.59M tok/s decode, single process
  (NEXT-MODEL-DATA 1.3; tokenizer32k_atomic on 2M ids). 10B tokens = 18.2 h single-core, 3.83B = 7.0 h.
  ESTIMATE linear on this host: 24 workers = 3.66M tok/s = 45.6 min per 10B; 48 threads = 7.32M tok/s
  = 22.8 min (SMT is usually <2x; budget 30-60 min, measured single-core basis unchanged).
- Network MEASURED: one 5 MB HF range request = 1.18 MB/s (9.5 Mbps, handshake included); 2.9 GB = 41 min;
  36.4 GB raw at that rate = 8.6 h single connection; parallel shards unmeasured (ESTIMATE 2-4 h if
  per-connection capped, DESIGN: 16 streams). Access risks MEASURED: `bigcode/starcoderdata` and
  `dclm-baseline-2.6t-pool` returned 401 unauthenticated; HF token required or fallback.
- Chat/agent unique pools MEASURED: <=1.91M tokens total (agentic-special 1.11M + chat 0.48M + oracle
  0.32M); 288 harness tasks (238 train/50 heldout), 8 families. At 3.83B mix target is 38.3M unique agent
  tokens; at 10B mix target is ~100M (4% x 10B / 4-epoch cap) = ~50-80x current supply; generation is the
  binding sub-constraint (DESIGN).
- Tokenizer is not frozen: `NEXT-MODEL-DATA` (12-11) chose 32k atomic (vocab 32,778, sha 6ee1e400...),
  `TOKENIZER-FINALMIX` (12-12) says ADOPT 64k stands (-11.25% tokens on final-mix heldout, gate >=10%).
  The 0.32B bin is 32k; a 64k decision requires re-encoding and a single recorded sha. Do not encode 10B
  before this is frozen (DESIGN gate).

### 2.2 SPEED (rank 2: blocks 7-30 day budgets once data exists)
- 650M step budget MEASURED: 8192 tok / 0.895 s = 9,146 tok/s; useful work 6 x 649.6M x 8192 = 31.9
  TFLOP/step = 35.7 TFLOP/s = 39% of bf16 90.5 TF. Peak 10.07 GiB; bandwidth ~12 GB/s average, not a
  bandwidth wall today. 650M step profile is NOT in the repo: top prep item is a 200-step `profile_step.py`
  run on the launch config (DESIGN).
- Measured 191M profile shares (older 718 ms step, same shape, PACK-FIGURE-RETRACTED; clean graph step
  today 323 ms): forward GEMM 3.1%, forward non-GEMM 20.6%, backward GEMM (bf16) 31.5%, backward
  non-GEMM 34.5%, AdamW8bit 3.6%, data 6.5%. Forward fp4 GEMM runs at 483 TF (87% fp4 peak); backward
  bf16 measured 81 TF. Non-GEMM is ~55% of step: even free GEMMs cap speedup at x1.54 (191M ~38k clean).
- SPEED-100K verdict MEASURED: 100k at 191M needs 114.8 TFLOP/s > 90.5 bf16 peak; bf16 dx GEMM alone is
  ~96 ms clean-equiv vs 82 ms total budget; realistic ceiling with named fusions ~31-33k (dw-fp4 path),
  ~45-55k only with dx-fp4 under graph + non-GEMM <10%. Fused CE saves 768 -> 128 MiB working set;
  fp4 dw raised dw_fp4 56 -> 89/103 projections, dx 89/103; packing is 0.28% of step, not 73%.
- 650M arithmetic ESTIMATE: 100k needs 390 TFLOP/s = 81% of fp4 483 TF with zero non-GEMM, not
  reachable near-term. 25k needs 97.5 TFLOP/s, above bf16 peak, so it requires fp4 backward dx+dw plus
  non-GEMM collapse. Scaling the 191M shares to 650M: 9.1k today -> ~12-14k with dw-fp4 + fused CE +
  fused AdamW (v3 stack, x1.3-1.5) -> ~20-25k only after dx-under-graph + kernel fusions. 50k/100k are
  DESIGN/architecture (MoE active params or fp4-only backward), not an engine-flag change.
- Graph state is contradictory: `train600m_smoke.toml` row says cuda_graph=true proven (9,149 tok/s) but
  its journal start row has cuda_graph=false (median 0.998 s, first 100 median 0.888 s); Phase 0 arm a
  journal has cuda_graph=true, 4,000 steps, median 0.883 s; config comments (2026-12-16) say capture
  segfaulted at HEAD cd1ece8. Re-prove capture + 200-step timing drill before budgeting any rate.
- Co-tenancy destroys rates MEASURED: identical config moved 15,641 <-> 19,751 tok/s (+/-20%) with one
  other GPU job; 191M clean 25,340 vs shared 15-20k. One-card lab = serialize all GPU jobs (gpulock).

### 2.3 MEMORY (rank 3: hard ceiling ~0.96B, blocks 1.5B+)
- 16.6 B/param peak at 8,192 tok/step (MEASURED 10.07 GiB / 649.6M); static 7 B/p = 4.24 GiB at 650M;
  activation/workspace 5.83 GiB is larger than static. Ceiling ~0.96B usable, 1.03B absolute.
- 1B is at the edge (ESTIMATE 15.5 GiB peak vs ~15 GiB usable): no room for eval, larger batch, or
  co-tenants; 1.5B needs 23.3 GiB. Levers buy little: token-step 4,096 -> ~1.05B max (ESTIMATE), slower;
  staged MoE fits 3B <=8.5 GiB/stage (MEASURED feasibility, quality unknown, zero FLOP savings, pilot
  required); CPU/NVMe offload untested here (DESIGN, expected bandwidth loss on 729 GB/s path).
- Checkpoint disk: ~6 B/param file = 3.6 GB at 600M (FIRST600M-SMOKE MEASURED), ~6 GB at 1B; with 59 GB
  free, keep 2 rolling checkpoints + final, prune old runs before building >10B tokens.

### 2.4 EVALUATION / BENCHMARKS (rank 4: cannot legitimately claim "strong")
- What exists MEASURED: `src/dormouse_train/eval/bpb.py` (held-out BPB; history of denominator bugs,
  0.971 retracted to 1.366; manifest fallback must be removed); local cached small slices in
  `app/eval100m/data/`: ARC-Easy 2x100, MMLU 2x100, GSM8K 2x100, HellaSwag 2x100, HotPotQA 2x100
  (HotPotQA excluded, substring check); `train/data/bench/` (arc_easy, mmlu, hellaswag, openbookqa,
  gsm8k, gsm8k_train JSON, 452 KB total); tools `eval_ckpt.py` (MMLU/ARC-Easy 100-item slices),
  `eval_mc.py` (MMLU-Pro/ARC-Challenge via HF `datasets`), `bench.py` (MMLU, ARC-Easy, HellaSwag,
  OpenBookQA, GSM8K), `eval_sources.py` (per-source BPB), `chat_eval.py` (stop/repetition, no judge),
  `agentic/evaluate.py` (checker exit 0, 8 families, 50 held-out tasks, transcripts kept),
  `depth_reason.py` (6 procedural tasks), `niah_eval.py`/`long_context_bench.py`, `tools/verified/`
  exact arithmetic tasks, `decontaminate_heldout.py`.
- Gap: `lm_eval` is NOT installed (import False; `datasets` True). No full-test-set public scores exist;
  n=100 slices give binomial SE ~7 pts at p=0.5, n=200 gives 3.1 pts at p=0.25 (MEASURED BENCHMARKS).
  No HumanEval/MBPP, no MMLU-Pro full run, no reference-model parity beyond SmolLM2-135M on 50 KB text,
  no contamination audit of benchmark items vs the new corpus, no CI on eval JSONs.
- Must build before any claim (DESIGN): frozen `eval-v1` suite with fixed prompts/tokenizer handling:
  held-out BPB on 20M disjoint tokens (0.2% of 10B) with per-source manifest and slice-own
  bytes_per_token; MMLU-Pro full (or MMLU full) + ARC-Challenge/Easy full test + HellaSwag validation +
  PIQA + GSM8K full 1,319 exact-match + HumanEval/MBPP + own agentic held-out expanded to >=500 tasks;
  bootstrap 95% CI; hash+MinHash contamination scan against train; score SmolLM2-135M/360M/1.7B through
  the identical harness as local references. Cost is forward-only; batch it, not batch-1 per option.

### 2.5 ARCHITECTURE EVIDENCE (rank 5: needed for final lift, cannot substitute for data)
- Shipped backbone MEASURED fits and learns: 15 layers, d1280, 20 heads, kv2, d_ffn 5120, 10 KDA : 5 GQA,
  ternary_native + NVFP4 read, block 0 at 4 bits, bf16 shadow + adamw8bit, int8 EMA/EF, vocab 32773.
- Phase 0 (DEC16 snapshot) MEASURED state: arm a plain P1 4,000 steps done (eval BPB 3.8689 @3999, peak
  10.067 GiB, median 0.883 s/step); arm a2 (AttnRes P1 diagnostic) running, 198/4000 steps at 00:36
  today; arms b/c/d P2/P3/anchor queued at 2,307/1,621/1,621 steps (isoFLOP 491.5M layer-apps). Gates
  pre-registered: G-pay B,C <= A-0.02 BPB; G-flat bits(R32)-bits(R3) <= +0.02; G-supervision per-pass CE
  decreasing; G-gate mean|gamma| > 0.01, loop_fwd = steps x (P-1), scan_carry = 0. Kill: both B,C fail
  G-pay => ship V1-plain.
- Negative evidence (MEASURED, no resurrection without new mechanism): LOOP-H G1 +0.0358; FERN anchor
  +0.0283; DEQ P8 .048 vs DEEP8 .816; MTP BPB 1.758 vs 1.362; MoE -0.0011 BPB at 1.7x time; GaLore
  +0.237 BPB; ternary master 76.7-98.7% vs >=99% gate; LSA mass 0.838 CLOSE; JEPA +17.9% BPB; search
  lift is the measured lever (PAPER Parallel, Inkling +61.5), knowledge-in-weights is weak at our scale.
- Hard rule: no architecture change ships without isoFLOP A/B >=0.02 BPB (or >=1.1x measured speed at
  loss parity) plus counter proof. At 0.5-1 tok/param even the best architecture is untrained.

## 3. Data acquisition plan to 10B+ tokens

### 3.1 Sources, licences, shares (10B target; web 72% incl math 12%, code 18%, chat 6%, agent 4%)

| component | share / tokens | source | licence (MEASURED BEST-DATA unless marked) | action / gate |
|---|---:|---|---|---|
| web | 72% / 7.2B seen | FineWeb-Edu `HuggingFaceFW/fineweb-edu` (sample-10BT/100BT parquet stream; pin sha 87f09149ef47) | ODC-By 1.0 + CommonCrawl Terms, training permitted | primary; ungated; upstream MinHash dedup |
| web (mix complement) | part of 7.2B | DCLM-baseline `mlfoundations/dclm-baseline-1.0` | CC-BY-4.0 card BUT research-only, not for production models; CC Terms | internal research only; 401 access risk; fallback FineWeb-Edu/RefinedWeb (ODC-By + CC Terms) |
| math | 12% / 1.2B seen (inside web) | Nemotron-CC-Math-v1 (owned row previously); OpenMathReasoning fallback | NCC-Math gated auto, license `other`, terms U; OpenMathReasoning CC-BY-4.0 | verify NCC-Math training clause before it enters the bin; OpenMathReasoning only 149M tok, insufficient alone |
| code | 18% / 1.8B seen | `bigcode/starcoderdata` (parquet stream, permissive per-file licenses, 250B tok) | gated auto; Stack v1 per-file permissive + opt-out | needs HF token (401 unauth measured); Stack v2 dedup deferred (SWH agreement + blob fetcher) |
| chat | 6% / 0.6B seen | SmolTalk / Smol-SmolTalk (`HuggingFaceTB/smoltalk`, `smol-smoltalk`) | Apache-2.0 (owned slice manifest) | stream parquet; target >=150M unique at 4-epoch cap |
| agent | 4% / 0.4B seen | own oracle + checker trajectories, 8 harness families | ours, checker exit-0 only | current unique <=1.91M vs ~100M needed; generate ~50-80k trajectories; cut share to web if pool < seen/4 |
| excluded | - | Nemotron-CC v2/v2.1 (NVIDIA internal-only agreement); RedPajama-V2 (no data grant); OpenHermes-2.5 (no license field); unknown-provenance `synth` row; `fw2_rus` (until Russian eval is a goal) | - | do not download |

Licence gate (DESIGN): every source manifest records source URL, sha/commit pin, license string,
access date, opt-out/dedup provenance, and a `release_ok` flag. Research-only sources (DCLM) may train
internal artifacts but cannot be named in a redistributable/commercial model claim; if the claim must be
unencumbered, use FineWeb-Edu + StarCoderData + SmolTalk + open math licence only (ESTIMATE: still
enough web/code volume for 10B).

### 3.2 Storage layout, dedupe, build time
- Freeze one tokenizer first (64k per TOKENIZER-FINALMIX, or 32k atomic per NEXT-MODEL-DATA); record
  sha in every manifest; do not mix vocabularies in one bin.
- Layout: `data-next/<tok-tag>/<source>/train-<NNNN>.bin` (uint16 flat) + `.bin.json` manifest with
  tokens (file_size/2), sha256, tokenizer_sha, recomputed bytes_per_token (both whole-stream and the
  exact scored eval slice), license/pin/access date, exact/near-dup stats, marker_token_counts.
  Held-out: `data-next/heldout.bin` 20M tokens (0.2% of 10B), stratified per source, disjoint by doc
  hash + MinHash cluster, its own manifest; never reuse a 0-byte or SFT heldout.
- Dedupe: exact sha256 of whitespace-normalized lowercase decoded text + repo `MinHashDeduper`
  (`src/dormouse_train/data/minhash.py`: 9-char shingles, 64 perms, 8x8 bands, ~0.8 Jaccard, 20k-char
  cap), seeded with heldout chunks to block leakage. MEASURED on the already-upstream-deduped hard15
  token stream: exact 0, near-dup 0.82% of chunks, keep 99.18%, pool multiplier x1.0083 (NOT x1.5);
  DEDUP A/B at 800 steps was +0.34 BPB (noise/shared GPU, inconclusive). Expect more duplicates in
  raw CC; do not budget an x1.5 data multiplier.
- Time budget for 10B tokens: download 36.4 GB at 1.18 MB/s = 8.6 h single stream (ESTIMATE 2-4 h on
  16 parallel streams, network unmeasured); encode 10B at measured 152,442 tok/s single-core = 18.2 h,
  ESTIMATE on 24 cores 45.6 min / 48 threads 22.8 min linear (budget 30-60 min with SMT overhead);
  dedupe cheap after upstream dedup (MEASURED 0.82% drop); 24-48 CPU workers also shard exact/MinHash
  and filtering; pipelined per shard: download -> exact/MinHash -> encode -> delete raw (peak raw <=2 GB)
  so 59 GB holds the 20 GB bin plus 2 rolling checkpoints (~4-12 GB); 10B bin (20 GB) also fits entirely
  in 106 GiB host RAM / page cache. For 20B tokens (40 GB bin) prune old runs/checkpoints first; 50B
  tokens (100 GB) exceeds 59 GB disk and would need the 125 GiB RAM plus external storage (DESIGN).
- Build gates (from NEXT-MODEL-DATA 5, DESIGN as trainer-load checks): G1 tokenizer sha match; G2
  bytes_per_token recomputed by the builder; G3 no cross-stream denominator, fail loud on missing
  manifest; G4 supervised mass == mask sum; G5 marker counts from written bin (>=1,000 each, tool/think
  >=100k at scale, retired id == 0, no id >= vocab); G6 model vocab == max_id+1; unique-supply audit
  with epoch caps (web/code <=2, chat/agent <=4); manifest token count == file size/2. Add G7 licence
  fields present and G8 heldout overlap == 0 (doc hash + MinHash).
- Sequencing: build 1B tokens first (ESTIMATE <1 day download+encode on parallel streams) to unlock a
  650M curve point; fill to 10B in parallel with GPU work; do not wait for a perfect 30B corpus.

### 3.3 Host CPU/RAM (EPYC 7443 24c/48t, 125 GiB; 106 GiB free) unlocks
- CPU parallelism: tokenization at 24-48 workers = 3.66-7.32M tok/s ESTIMATE (45.6-22.8 min per 10B,
  basis 152,442 tok/s single-process MEASURED); dedupe (exact + MinHash, 24-48 processes), benchmark
  contamination scans, quality filters, manifest hashing, and pytest run CPU-side in parallel without
  touching the GPU queue. Download is the network limit, not CPU (1.18 MB/s/connection MEASURED).
- RAM-resident corpus: 10B uint16 = 20 GB = 18.6 GiB = 18% of 106 GiB available; raw 36.4 GB (33.9 GiB)
  plus token bin 20 GB (18.6 GiB) = 52.5 GiB, fits in RAM together, so disk 59 GB stays for checkpoints
  and the token bin can live in page cache or /dev/shm. Dataloader read was 47 ms = 6.5% of a 718 ms step
  at 191M MEASURED (PACK-FIGURE-RETRACTED); page-cache resident bins remove NVMe latency (ESTIMATE ~1.07x
  once prefetched, 191M measurement). 125 GiB also holds staged checkpoints and reference models (e.g.
  SmolLM2-1.7B fp32 ~7 GB) beside the corpus.
- Optimizer/state offload at 1B+ over 15 GB/s PCIe (DESIGN/ESTIMATE): state is 7 B/p = 7 GB at 1B (4 GB
  weights+grads GPU, 3 GB AdamW8bit+EMA host). Offloading AdamW8bit+EMA (3 B/p) transfers grads 2 B/p
  down + updated weights 2 B/p up = 4 B/p/step = 4 GB at 1B; at 15 GB/s = 0.267 s/step (650M: 2.6 GB
  = 0.173 s). Compared with the 0.895 s 650M step that is 19% if
  serial; at 25k target (0.328 s/step at 8,192 tok) 0.267 s is 81% of the step, so it requires async
  overlap with compute (0.33-0.9 s available, full overlap arithmetically possible, unmeasured).
  VRAM saved: 3 GB at 1B (2.8 GiB), peak 15.5 -> ~12.5 GiB ESTIMATE, which makes 1B fit with ~2 GiB
  headroom; at 1.5B it saves 4.5 GB, peak 23.3 -> ~18.7 GiB, still over 16 GiB, so offload alone
  unlocks ~1B, not 1.5B dense (that needs grad/activation chunking too). Host RAM cost: 3-4.5 GB =
  3-4% of 106 GiB available. Offload only EMA (1 B/p) needs 2 B/p weight copies = 0.133 s/step at 1B
  for ~1 GiB VRAM, a poor trade versus the full 3 B/p state offload.

## 4. Lab operating system (DESIGN, built on existing repo mechanisms)
- One-GPU queue: append-only `train/runs/queue.jsonl` (or `.bulba/state.md`): job id, config sha,
  commit, owner, expected steps/tokens, wall estimate, pre-registered gates + kill rule, status
  (queued/running/done/killed/blocked), journal path. Exactly one active job; claim enforced by
  `train/gpulock.py`; never co-tenant (MEASURED +/-20% rate noise). Priority: correctness gates > speed
  gate > architecture gate > production run > exploratory.
- Journals/state: every run `runs/<id>/run.jsonl` (start, code_identity, step, eval, end; counters
  lowbit_calls, lowbit_gemm_share, param_clip_scaled, peak_gib, tok_s); read via CLI `status`, never
  grep logs; every claim cites a journal row or named file; record failures as BLOCKED/negative, not
  silently retried (one retry with new evidence, then stop and report).
- Regression suite: `make check` = file-size, anti_slop, ruff, ruff format, mypy, pytest 138 test files
  with coverage `fail_under = 80` (train pyproject), `tools/repro.py`; named gate tests
  `test_bpb_gate`, `test_base_gate`, `test_manifest`, `test_journal_kinds`, `test_stop_gate`,
  `test_gpu_cpu_parity`, `test_kda_fla_parity`. Every bug fix leaves a runnable check; no deleted or
  weakened test; numerical math checked against an external anchor (numpy/formula), never golden hashes
  of our own run.
- Pre-launch drill (every long run): 200-step timing + peak + loss-parity on the launch config; manifest
  and tokenizer-sha load check; checkpoint/resume drill (100 steps -> kill -> resume continuity);
  counters must move when a flag is on (zero counter = void run, KDA 0-backward lesson); fixed heldout
  batch ids and denominator; epoch caps enforced; eval cadence at 500M-1B token intervals.
- Eval as code: frozen `eval-v1` scripts + JSON outputs under `runs/eval-v1/<ckpt>/`; bootstrap CIs
  stored with n and bytes; decontamination check run at corpus build and re-run if corpus changes;
  reference-model scores stored beside ours in the same table.
- Disk ledger: track 59 GB free, checkpoint size ~6 B/p, prune old runs only after copying the journal
  and final eval JSONs; keep 2 rolling checkpoints per active run; archive manifests/evals (<MB).

## 5. Phased roadmap (30 days, one card) and honest claim

Week 0 (Dec 18-21): close Phase 0 + freeze contracts.
- Finish Phase 0 a2/b/c/d; compute G-pay/G-flat/G-supervision/G-gate from journals; decide plain vs loop
  (plain unless all gates pass). Exit: written verdict file; architecture choice fixed.
- Fix launch blockers: manifest for train/heldout, tokenizer freeze (64k or 32k) with sha, 650M timing
  drill (200 steps: graph capture, peak, tok/s, sparse profile), resume drill, heldout contract.
  Exit: all drills pass and journal-attested; 200-step profile table for 650M exists.
- Freeze `eval-v1` and score current 400M/191M + SmolLM2-135M through it; record with n and CI.
  Exit: eval table produced by one command; contamination check available.
- Start data stream: download/encode 1B tokens (parallel HF streams), validate G1-G8. Exit: 1B manifest green.

Week 1 (Dec 22-28): speed to >=15-20k at 650M + 10B corpus.
- Speed sprint on 650M: enable/prove fp4 dw (already in v3), fused CE, fused AdamW8bit, step cache;
  attack non-GEMM (glu epilogue, KDA project); if dx-under-graph fix exists, test both; each arm gated by
  200-step drill >=1.1x with max|dLoss| parity; kill anything <1.1x. Profile_step before/after.
  Exit: 650M >=15k tok/s (ESTIMATE 20-25k stretch) or a measured ceiling statement with the binding
  kernel named; no loss divergence.
- Data build to 10B in parallel (CPU/network), stream-delete staging, dedupe seeded by heldout.
  Exit: >=10B-token corpus with complete licenses/pins/manifests and 20M disjoint heldout; or documented
  shortfall with pre-registered fallback (5B run or cut agent share).
- Train 650M (or loop variant iff Phase 0 passed) on first 1B tokens at achieved speed. Exit: heldout BPB
  curve + eval-v1 baseline vs SmolLM2-135M; checkpoint/resume proven on the production config.

Week 2 (Dec 29-Jan 4): production pretrain on 10B.
- Launch 650M on 10B tokens at achieved speed (4.6 d at 25k; 12.7 d at 9.1k; if <12k use 5B budget to
  finish in <=7 d). Eval at 2B/5B/10B; watch loss spikes, grad norm, peak GiB, tok/s, counters.
  Exit: full 10B seen (or declared reduced budget), BPB trajectory matches expected scaling, no
  divergence, eval-v1 run at final checkpoint.

Week 3 (Jan 5-11): post-train and capability measurement.
- Phase 2 SFT: oracle-generated trajectories across all 8 families + chat; >=15% supervised oracle
  tokens, replay 0.25, restart from pretrain base; expand held-out tasks to >=500. Measure pass@1/8/64
  per family train/heldout separately. Run 200-step GRPO pilot only if train pass@1 >=20% AND
  pass@8-pass@1 >=10 pts; else stay in SFT. Exit: pass@k table; RL decision recorded; final eval-v1
  table across BPB + public MC/GSM8K/code + own agentic harness.

Week 4 (Jan 12-18): scale decision and claim.
- Fork: if speed >=25k and corpus >=20B -> launch 900M on 18-20B (~9 d at 25k, 22 tpp, fits 14 GiB peak)
  as next model; if speed <15k -> stay 650M and extend toward 23.7B in 30 days; adopt loop only if
  Phase 0 gates passed and replicate at 650M on >=1B tokens.
- Exit: final artifacts with hashes (corpus manifest, tokenizer, checkpoint, journals, eval JSONs);
  claim below drafted; all negative/killed arms listed in the plan/lessons file.

Honest final claim (template; fill only after journals exist):
"Dormouse 650M (649,638,543 params; ternary body + NVFP4 read, 2:1 KDA:GQA, int8 optimizer/EMA) was
trained from scratch on X unique tokens (manifest sha256 ..., Y days at Z tok/s on one RTX 5070 Ti
16 GB, peak P GiB) and evaluated with frozen eval-v1 on M benchmarks: held-out BPB on 20M tokens
(per-source), MMLU-Pro (n=..., 95% CI), ARC-Challenge/Easy (n=...), HellaSwag (n=...), GSM8K (n=...),
HumanEval/MBPP (n=...), and own agentic held-out (n=...); reference SmolLM2-135M/360M scored through
the same harness. It does/does not beat the 135M reference on held-out BPB; no frontier or RL quality
claim is made unless the pass@k and RL gates above pass."
What is NOT honestly claimable after 30 days on this card: frontier-level knowledge or agentic
quality, anything on 50B+ tokens, or a "strong" label from 1 tok/param runs. What is claimable: a
self-contained, licence-audited, reproducible one-card lab result at ~10B tokens (15.4 tok/param)
and, if speed reaches >=25k, a 900M/18-20B model near Chinchilla.

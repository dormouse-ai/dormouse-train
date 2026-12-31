# Inference efficiency audit (2026-12-12)

Checkpoint: `runs/sft_posttrain_fix3/ckpt.pt` (193.5M params, 12 layers,
pattern kda/kda/gqa = 8 KDA + 4 GQA layers, d_model 768, n_heads 12,
n_kv_heads 2, head_dim 64, loop_passes 1, **seq_len 1024**).
All numbers this session: CPU fp32, 8 threads, shared box (training loops
on both GPUs). Timings drifted up to 2-4x between runs with box load;
paired A/B ratios in the same process are the reliable part.

## Baseline (MEASURED, CPU fp32, this checkpoint)

| case | result |
|---|---|
| prefill 128 tok | 0.579 s, 221 tok/s |
| prefill 256 tok | 0.810 s, 316 tok/s |
| prefill 512 tok | 1.435 s, 357 tok/s |
| prefill 1024 tok | 3.818 s, 268 tok/s |
| TTFT (prompt 136 / 512 tok) | ≈0.6 s / ≈1.4 s (prefill to last-position logits) |
| decode batch1 eager, after 512 prompt | 14.65 tok/s (68.2 ms/tok) |
| decode batch1 eager, after 128 prompt | 16.89 tok/s (59.2 ms/tok) |
| session allocation | 0.7 ms |
| prefill 2048 tok | **refused** `LoudError` (RoPE table is 1024 wide) |

2k/8k/32k-token prefill on this checkpoint does not exist: the window is
1024 and serving refuses longer prompts (`context_length_exceeded`).
GPU numbers: **not measured**. At every poll (3x, within 5 min) GPU0 held
9.4 GiB/100% and GPU1 5.7 GiB/100% under training loops, so no free
window; per instructions no GPU run was started. Prior recorded context
only (different, 400M checkpoint, RTX 5070 Ti): CUDA-graph decode
241.8 tok/s batch1 vs 18.4 eager (`research/BENCHMARKS.md:17`).

## Serving path map (where prefix is recomputed today)

- `src/dormouse_train/model/decode.py:170` `DecodeSession`: per-(pass,
  block) state. KDA: `S [1,12,64,64]` fp32 + conv history `[1,3,packed]`.
  GQA: `k,v [1,2,max_seq,64]` pools allocated full-length.
  `prefill` (`:431`) tiles the KDA chunk (64) then steps the remainder;
  `step` is incremental within a turn; `capture` (`:747`) graphs it.
- `tools/serve_openai.py:394` `Engine.generate`: **new `AgentSession`
  per request**, full prefill of the rendered history, eager steps.
  Nothing is retained across requests. The graph is never captured here.
- `tools/agentic/evaluate.py:66` `AgentSession.prefill`: session is kept
  for an episode but `prefill` zeroes every state and re-runs the whole
  rendered history **every turn** (call site `:395`). No per-turn KV
  retention. (Within a turn, decode is incremental; the 103s-era full
  recompute per token is gone, the per-turn full prefill is not.)
- Audit note: `AgentSession.prefill` hardcodes gate clamp 0.5 and skips
  the `loop_gqa_every` stride that `DecodeSession` applies. Identical at
  passes=1 (all shipped agent checkpoints); divergent above that.

Memory geometry (arithmetic from config): GQA KV is
4 layers x 2 heads x 2 (K+V) x 64 x bytes = 4096 B/tok fp32
(2048 B/tok bf16): 8k -> 33.6 MB, 32k -> 134.2 MB, 256k -> 1.07 GB.
KDA state is length-independent: 8 x 12x64x64x4 B = 1.57 MB (+0.10 MB
conv). Live session at seq 1024 fp32 ≈ 5.8 MB state.

## Improvement implemented: exact-prefix state cache

`PrefixCache` (`decode.py:103`), `DecodeSession.prefill_cached` (`:668`),
wired behind `--prefix-cache-mb` (default off) in both
`tools/serve_openai.py:320` and `tools/agentic/evaluate.py:631`
(shared across episodes there, across requests in the server).

- Keys are raw `int64` bytes of a block-boundary prefix (block = 64, the
  KDA tile): hits are exact token-prefix matches by construction.
  256-token blocks (the obvious default) would never hit cross-request:
  the system prompt is 122 tokens and first-turn prompts share only
  129 tokens (measured on `runs/sft_posttrain_fix3/transcripts`).
- Snapshot = GQA KV slices + KDA `S` and conv history + greedy token.
  Resume continues with the same 64-token window kernels: KDA via new
  `packed_hist` carry (`model/kda.py:247`, conv reads the previous
  chunk's last packed rows instead of zero pad), GQA via
  `attend_from` over the restored pool at absolute positions (`:601`).
- LRU with byte budget (`store` evicts oldest; oversize snapshots are
  not kept). Cache binds to its first model: another model's states are
  never served (tested). Device/dtype mismatch is a miss. Not
  thread-safe by itself; the server calls it under the engine lock.
- Hit rate on the transcript workload (3 episodes, 12 turns, 5309 prompt
  tokens, MEASURED): 61.5% of prompt tokens served from cache at block
  64 (token-level simulation: 56.7% per-episode-only, 53.0% at block
  128, 38.6% at block 256).
- A/B, same process, CPU fp32 (MEASURED, load-noisy): identical repeat
  prompt speedup 2.5-4.8x at 512 tok, 9.2-12.1x at 1024 tok (suffix =
  one 64 block); synthetic growing-episode turns 1.8-3.3x; **real
  transcript turns 1.08x total** (35.2 s cold vs 32.7 s cached).
  The modest real-workload number is the parity constraint below:
  processing the suffix in 64-blocks keeps bit-parity but runs GEMMs
  at 1/8 the width of a cold window, so a ~38% suffix costs nearly
  what the saved 62% would have. A single-window suffix measured
  1.22x but broke bit-parity on the small model; reverted.
- Parity: small CPU model (tests/test_prefix_cache.py, 5 tests) -
  cache-hit last logits are **bit-identical** (`torch.equal`) to cold
  prefill, greedy continuations match 16 steps, divergent-prefix and
  cross-model tests pass, eviction holds budget. On the real
  quantised checkpoint fp32 max logit diff is 2.5e-5..7.3e-4 (logit
  scale ~10s) with argmax agreeing on all 12 transcript turns; bit
  equality does not hold there because lowbit GEMM tiling varies with
  sequence length. GPU bit-parity is not claimed: a carried KDA state
  disables the FLA kernel (`kda.py` `_chunkwise` guard), so the cached
  path is eager on GPU.
- Tests: `test_prefix_cache + test_decode + test_kda +
  test_serve_openai` = 81 passed, 1 skipped (pre-existing: missing
  `runs/masterpiece/ckpt.pt`). ruff and mypy clean on changed sources.
  Full `make check` not run. No commit; `evaluate.py` also carries
  another agent's uncommitted diff (disjoint hunks: passes plumbing).

## Cost arithmetic (assumptions stated; BYN)

Electricity 0.30 BYN/kWh (ESTIMATE). Rental 30 BYN/day for the 4GB
H100 tier is REPORTED by the owner, unverified.

- Training, local electricity: fix3 wall throughput MEASURED from
  `runs/sft_posttrain_fix3/run.jsonl` = 4,194,304 tok / 1020 s =
  **4,112 tok/s** including evals. At the observed 226 W GPU draw:
  1M tok = 243 s = 0.0153 kWh = **0.0046 BYN/1M tok**, GPU-only
  (ESTIMATE; ~0.007 with a 1.5x system allowance).
- Training, rental arithmetic at the stated 25k tok/s: 40 s/1M tok,
  2.16e9 tok/day -> **0.0139 BYN/1M tok** (arithmetic on REPORTED
  price). At 4,112 tok/s-equivalent it would be 0.085 BYN/1M.
- Inference, local: MEASURED decode 14.65 tok/s (CPU fp32) -> 1M
  generated tokens = 18.9 h; at an assumed 200 W system draw =
  3.78 kWh = **1.13 BYN/1M tok** (ESTIMATE from measured tok/s).

## Verdict vs targets

- Decode >= 500 tok/s GPU batch1 short context: **not measured** (no
  GPU window). Prior graph number on a 2x-larger checkpoint is
  241.8 tok/s; this checkpoint is smaller but that is not a
  measurement. Gap: unknown.
- Biggest remaining decode lever (named, not implemented - one fix
  only): the server never captures a CUDA graph (`capture` exists,
  serve creates a fresh session per request and steps eager). The
  prior eager->graph ratio on the other checkpoint was 13.1x. That,
  plus session reuse in `Engine`, is the next change if GPU windows
  confirm it.
- Prefix cache: worth keeping behind the flag for repeat/system-prefix
  traffic (2.5-12x prefill on repeats); for single-episode agent
  turns the measured win is small (1.08x) until suffix processing can
  widen without breaking parity.

# Chunked training with state carry (650M latent MoE, C=2048 -> 32k)

## What already exists (facts from wt-v3 tree, 2026-12-26)

- **KDA train state**: `KDA.run(x, counters, state0)` (`kda.py:1175`) accepts
  `state0 [b, n_heads=20, head_dim=64, head_dim=64]` fp32 (327,680 B/layer/seq)
  and returns the new `S_T`, differentiable (eager `_chunks` loops chunks with
  autograd). `state0 is not None` **disables the FLA path** (`kda.py:1186,1462`)
  and falls back to the eager fp32 `_chunks` (`_chunks` = 32 solve_triangular per
  2048 chunk), so `sleep_fwd` with carry is much slower than the normal path.
  The `_KdaPackFast` conv is fused and has no train carry (`kda.py:594`);
  only `S` crosses chunks, not the last 3 packed q|k|v rows (conv4 history).
  Decode carries both: `_KDAState` = (`S` fp32, `conv` last 3 packed rows)
  (`decode.py:79`, `_block_window` computes `conv = project(normed[:, -3:])`).
- **FLA supports state**: installed `fla.ops.kda.chunk_kda` takes
  `initial_state [N,HV,K,V] fp32` + `output_final_state`; `ChunkKDAFunction.backward`
  returns `dh0` (gradient for initial_state). But local adapters do not thread it:
  `dormouse-kernels/src/dormouse_kernels/engine/kda_fla.py::chunk_kda_fla` hardcodes
  `output_final_state=True` and no `initial_state`; `kda.py::_ChunkKdaNorm`
  hardcodes `initial_state=None` and discards `dh0` (`dq,dk,dv,db,dg,_,_,_`);
  the WY fast branch (`kda.py:831`) also passes `initial_state=None`.
- **GQA train state**: `GQA.project_kv` + `GQA.attend_from(x, kv, positions)`
  (`gqa.py:618,622`) and `Block.project_kv` / `forward_with_kv` (`block.py:471,480`)
  exist, but only for inference/prefix sharing: `attend_from` builds a dense
  causal mask `[b,1,C,prefix+C]` and uses SDPA (no FLA parallel_attn), no sliding
  window, no gradient test through cached KV. Train path ignores it:
  `Block._branch` returns `state=None` for GQA (`block.py:358`), `_run_carry`
  cannot pass `positions` (`model.py:308,428`).
- **Chunk loop exists as `sleep_chunks`**: config `model.sleep_chunks` splits
  each `seq_len` window into equal chunks; `model_loss._sleep_loss` (`model_loss.py:74`)
  loops chunks, carries `state_out` list per block through `_hidden(..., state=carry,
  state_out=out)`, averages chunk CE weighted by supervised mass. BPTT through
  the carry is intentional and tested (`tests/test_model.py:488`). Limitations:
  - config refuses `attnres=true` (`config_validate.py:424`) and `pack_docs>1`
    (`config_validate.py:109`); 650M latent has `attnres=true`.
  - `graph.py:147` refuses `cuda_graph=true` with sleep_chunks>1 (eager only).
  - GQA state is `None` => GQA layers attend only inside each chunk (implicit
    window C=2048), KDA carries exact full state.
  - no conv carry (first 3 tokens of each chunk see zero conv history).
  - memory grows with #chunks: block-level checkpoints hold every chunk's block
    input (15 blocks x C x d bf16 = 78 MB/chunk) + hidden per chunk; 16 chunks
    at 32k = ~1.4 GiB extra (linear, not flat).
- `DecodeSession` already defines exact carry semantics (`_KDAState`,
  `_GQAState`, `_prefix_state`), a useful oracle for train parity tests.

## Plan (files, step by step)

1. **FLA KDA state plumbing** (`dormouse-kernels/src/dormouse_kernels/engine/kda_fla.py`,
   `src/dormouse_train/model/kda.py`)
   - `chunk_kda_fla(..., initial_state=None, output_final_state=True)` -> forward
     `initial_state=s0` (fp32), return `(out, final_state)`; `_chunk_kda_bf16_fla`
     and `_ChunkKdaNorm.forward(..., state0)` pass it; `_ChunkKdaNorm.backward`
     receives `dht` and returns `dh0` for `state0` (plus `None` for ints); WY
     fast branch either refuses `state0` or gets initial_state/dh0 too.
   - Remove `state0 is None` guards (`kda.py:1186,1462`); keep eager `_chunks`
     fallback verified numerically (`kda_fla` vs eager state+grad parity test).
   - Add conv carry to `KDA.run`: input optional `conv0 [b,3,1536]`, prepend to
     projected packed (or pass 3-token prefix through fused pack/conv), return
     `(S, conv_last3)`; in train tuple state. Note packed = d_kv + 2*d_kv_kv = 1536.
2. **Model carry** (`model/model.py`, `model/block.py`)
   - Extend `state`/`state_out` entries from `S` to per-layer tuple
     `(S, conv)` for KDA and `(k_cache, v_cache)` (or slot in a preallocated
     buffer) for GQA; thread absolute `positions = arange(start, stop)` from
     `_sleep_loss` through `_hidden` -> `Block.run` -> GQA.
   - Generalize `Block._branch`/`run` to return a state for GQA too.
   - AttnRes: thread state through `_hidden_attnres` (`_attnres_block`,
     `attn_write`/`run_parts` already take `state0`); for `loop_passes=1`
     (650M latent) this is a straight per-block carry. For P>1 keep per-pass
     reset (or carry last pass only) and document.
3. **GQA cross-chunk attention** (`model/gqa.py`) — choose:
   - **(A) sliding window W=2048/4096 (recommended)**: keep last W rotated K/V
     per layer (bf16: 2.56 KB/token -> 5.24 MB at W=2048, 10.5 MB at 4096).
     Each chunk concatenates cached K/V with current rotated K/V, causal mask with
     window cutoff (`key_pos > pos-W`), RoPE q at absolute positions. Reuse/extend
     `attend_from` with a window mask + optional FLA parallel_attn; detach cache
     at chunk boundary (truncated BPTT, standard SWA). Semantics change: GQA
     layers become windowed, KDA stays unbounded state (matches hybrid design).
   - **(B) exact full-context GQA**: cache all prefix K/V (2.56 KB/token =>
     84 MB @32k, 335 MB @128k) and mask `key_pos <= pos`; same O(seq^2) attention
     cost (~1.5 s/step GQA alone at 32k, vs 24.3 ms at 8k docs) -> linear time
     requires (A).
4. **Chunk-level checkpointing** (`model/model_loss.py`)
   - Wrap one chunk's `(hidden, loss_chunk, aux, state_out)` as a single
     `torch.utils.checkpoint.checkpoint(fn, x_chunk, *state_in, use_reentrant=False)`
     with explicit output `state_out`. Saved per chunk = `x_chunk` [1,C,d] bf16
     (5.2 MB) + state_in (~3.4 MB fp32 KDA) instead of every block input; peak
     memory = one chunk's recompute, flat in #chunks (plus O(chunks*state) ~55 MB
     at 16 chunks if BPTT, ~3.4 MB if states detached). Inside chunk drop nested
     block checkpoints (recompute once) or keep a cheap subset.
   - BPTT vs detach: exact BPTT via FLA `dh0` is available; however KDA decay
     init alpha~0.982/step (half-life ~38 tokens) makes cross-chunk state grad
     tiny at start. Default: detach state between chunks (truncated BPTT at C)
     for speed/memory; add config flag `sleep_bptt=true` to keep autograd through
     state when wanted. Note current tests require BPTT by default — do not
     flip default without updating them; implement chunk checkpoint first.
5. **Config/eval/train plumbing**
   - Long run: `seq_len=32768, sleep_chunks=16, pack_docs=1, cuda_graph=false`;
     `attnres=true` only after step 2.
   - **MoE capacity**: `moe_capacity=256` is absolute slots; at C=2048 batch 1
     total tokens=2048, E64 top-1 mean=32/expert -> cap 256 = 8x padding/drop
     (vs 2x at 8192 tokens). Set capacity ~64-96 for chunked config or use
     `moe_dispatch="overflow"`; capacity is non-param buffer-friendly but must
     be >= mean (drops/load balance change).
   - Eval: heldout 131,136 tokens; `_evaluate` uses `config.model.seq_len` windows
     -> only 4 batches at 32768 (131136/32769=4). Add eval-on-sleep-chunks mode
     (score chunks with carried state on smaller windows) or cap eval_batches<=4.
   - Optimizer/schedule once per 32k window (not per chunk); tokens=32768/step.
   - Verify train state == decode state: KDA fwd with carry across chunks must
     match `DecodeSession` prefix state (bitwise-ish tolerance) on a small
     fixture; add GPU test for FLA initial_state grad parity vs eager.

## 32k estimate (650M latent, C=2048, 16 chunks, W=2048 GQA window)

State sizes: KDA S 10*327,680 B = 3.28 MB fp32 + conv 10*9,216 B ~0.09 MB per
sequence; GQA window 5 layers * 2 kv * 64 * 2 * 2 B * 2048 = 5.24 MB; full
32k exact KV = 84 MB. Per chunk carry ~8.6 MB (window) / 87 MB (exact).

- **VRAM**: measured one 8192-token step (same 650M config, grad-checkpoint,
  cuda_graph): 7.30 GiB peak alloc / 8.78 GiB reserved (bench), 6.82 GiB journal
  peak. Chunked 32k with chunk-level checkpoint: peak ~ one 2048-token chunk
  (weights+optimizer+code ≈ 4.5-5.5 GiB + chunk activations ≈ 1-2 GiB) +
  ~0.1-0.2 GiB checkpoints/states -> **~7.5-9.5 GiB, flat in seq** (fits 16 GiB).
  Current `sleep_chunks` (block checkpoints, no chunk checkpoint) adds ~1.4 GiB
  linear at 16 chunks -> ~9-10 GiB. Exact full KV adds 84 MB only; unchunked
  32k with block checkpoints saves block inputs 15*84 MB ~1.3 GiB + GQA recompute
  buffers, likely 10-13 GiB but quadratic attention.
- **Time**: KDA+MoE are linear in tokens (4x 8k tokens); GQA windowed W=2048 is
  ~2x per-token attention pairs vs 2048 (C+W=4096). With graph off (sleep path
  refuses cuda_graph) and eager overhead, estimate ~55-80 ms per 2048 chunk
  (subject to MoE capacity fix; cap256/8x padding would blow this up) ->
  **~0.9-1.3 s/step for 32k (~25-35k tok/s)** with windowed GQA. Exact full GQA
  adds ~1.5 s/step (64x the 24.3 ms 8k GQA) -> ~2.5-3 s/step. These are
  estimates; measure 20-50 steps after implementation.
  (Estimate anchored on measured graph step; eager is slower, not benchmarked.)

## Risk list

1. Files occupied: `model/kda.py` (mtime 12:43), `model/gqa.py` (12:39),
   `model/model.py` (12:24), `config*.py` edited by other agents today; we did
   not edit them. Implementation must wait/rebase; only `research/longctx/*`
   changed here.
2. Conv state missing in current sleep carry -> 3-token discontinuity at every
   chunk boundary; must fix or quality gate invalid.
3. FLA state path: `_ChunkKdaNorm` drops dh0; WY fast branch and grouped/log-decay
   paths need state variants; FLA initial_state requires fp32; verify eager vs
   FLA state+grad parity (quality gate on short run).
4. GQA chunking is a model change: window W changes semantics if W<32k; exact
   KV keeps O(seq^2) time. Existing checkpoints were trained with 2048-doc
   attention; long-context is a different task, BPB not directly comparable
   (even same-token 200-step delta was -0.014 BPB).
5. BPTT across 16 chunks: long graph + memory; default detach (truncated BPTT)
   cuts cost, but changes gradient semantics; decay ~0.982/token suggests small
   early effect, monitor.
6. `attnres=true` + `sleep_chunks` refused; needs `_hidden_attnres` threading or
   disabling attnres (different architecture).
7. `cuda_graph` refused with sleep_chunks>1 -> eager runs slower; per-chunk graph
   replay incompatible with exact BPTT across chunks.
8. MoE capacity 256 absolute slots -> 8x padding at C=2048; retune to 64-96 or
   overflow; changing capacity alters dropped tokens/load balance.
9. Eval at seq_len 32768 fits only 4 heldout batches (131,136 tokens); need
   chunked eval or smaller eval window; otherwise eval_batch refusal.
10. Disk: /home is 100% full (2.5 GB free); trainer final ckpt is 2.6 GB even
    for a 2-step benchmark. Use /dev/shm for benchmark `train.out` (or free disk)
    before any long run.

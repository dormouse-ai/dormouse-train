# Long-context 650M latent MoE on wt-v3 (2026-12-26)

Configs: `research/longctx/650m_moe_latent_seq8192.toml` (seq_len=8192, pack_docs=1),
`650m_moe_latent_seq2048.toml` (seq_len=2048, pack_docs=4, eval_batches=64) — both
8,192 tokens/step, same seed/data stream windows. Benchmarks under
`flock /tmp/opencode/gpu_opt.lock`, RTX 5070 Ti, current dirty wt-v3 tree
(other agents' WIP active; we touched no shared src files).

## 1. seq_len 8192 measurements

| metric | seq 2048, pack 4 (4 docs) | seq 8192, pack 1 (1 doc) | delta |
|---|---:|---:|---:|
| bench median ms/step (50 steps, synced, graph) | 197.74 | 246.73 | +48.99 (+24.8%) |
| trainer median step_s ms (200 steps, real data) | 190.4 | 239.5 | +49.1 |
| tokens/s | 41.4k | 33.2k | |
| bench peak alloc / reserved GiB | 7.300 / 8.777 | 7.302 / 8.781 | +0.002 |
| trainer peak_gib (journal) | 6.813 | 6.815 | |
| heldout BPB @50/100/150/200 steps | 3.1617 / 2.9364 / 2.7510 / 2.6617 | 3.2042 / 2.9553 / 2.7478 / 2.6478 | final -0.0139 |
| heldout loss @200 | 8.4679 | 8.4237 | -0.0442 |
| 200-step wall s (incl build+capture+4 evals+ckpt save) | 69.8 | 72.3 | +2.5 |

- GQA layer fwd+bwd alone (bf16, plain GQA, 8192 tokens): 4x2048 = 6.41 ms,
  1x8192 = 12.08 ms (x1.88; attention portion ~1.9 -> ~7.6 ms, x4). Over 5 GQA
  layers that is ~+28 ms of the +49 ms step delta; the rest is KDA/batch-vs-seq path.
- BPB is evaluated on the same 131,072 heldout tokens (16x8192 tiles vs 64x2048
  tiles; heldout has 131,136 tokens). Not a parity task: doc-span differs
  (8192 one window vs 4 independent 2048 docs). Delta -0.014 BPB at 200 steps.

### What seq 8192 needed / what broke
- Config only: `seq_len=8192`, `pack_docs=1`. RoPE `max_seq` is taken from
  `config.seq_len` (`block.py:275`); no separate knob.
- `kda_chunk=64` divides 8192; DormouseModel window must be a whole multiple of
  seq_len (`model.py:346`).
- FLA `parallel_attn` works at 8192 (Triton BT=64/BS=32/BK=BV=64, no fallback);
  flash kernel keeps memory flat (same peak as seq 2048).
- evals: `TokenBin.eval_batch` tiles non-overlapping `seq_len+1` spans from token 0;
  heldout 131,136 tokens allows at most 16 batches at 8192 (16*8193=131088) and
  64 at 2048. Used 16 vs 64 for equal 131,072 scored tokens.
- Nothing broke. Only trap: trainer saves a 2.6 GB final ckpt even for benchmarks;
  /home disk was 100% full (2.5 GB free), so runs used `/dev/shm` for `train.out`.

## 2. Chunked state-passing training (C=2048, 32k window)

See `research/longctx/STATE-PASSING.md` for the full step/file plan, 32k estimates
and risk list.

## 3. State-passing implementation (2026-12-26)

Design: `STATE-PASSING.md`; config: `research/longctx/650m_moe_latent_seq32768.toml`
(`seq_len=32768, sleep_chunks=16, pack_docs=1, cuda_graph=false, gqa_window=2048,
moe_capacity=64, eval_batches=4, attnres=true, loop_passes=1, sleep_detach=false`).

- KDA: existing `state0`/`conv0` plumbing (`kda.py:1181`), FLA `initial_state`
  (`kda_fla.py:26`) and `_ChunkKdaNorm` `dh0` (`kda.py:900`) were already in the
  worktree; `Block._branch` now returns `(S, conv)` and carries the last 3 packed
  projection rows (`block.py:361`), so conv history crosses 2048-token chunks.
- GQA: `GQA.run` keeps a rotated KV cache and attends prefix+chunk with a causal
  sliding window (`gqa.py:735`); window attention uses the sm120 FLA wrapper with
  `W` (`gqa.py:225`, `:556`), falling back to blockwise SDPA for CPU/OOM-safety.
  `gqa_window=0` keeps exact KV; the 32k config uses W=2048.
- Model: carry state is a 2-tensor tuple per block (`(S, conv)` KDA, `(k, v)` GQA);
  absolute `positions` thread through `_hidden` -> `Block.run`/`attn_write` ->
  `_hidden_attnres` (`model.py:518`, `:834`, `:984`). AttnRes carry allowed at
  `loop_passes=1`, refused for `loop_passes>1` (`config_validate.py:430`).
- Loss: `_sleep_loss` wraps each chunk in `torch.utils.checkpoint` when
  `grad_checkpoint`, passes flattened state, optional `sleep_detach`, and counts
  chunk checkpoint blocks (`model_loss.py:131`). Exact BPTT is default.

### Verified CPU (gate d)

- `CUDA_VISIBLE_DEVICES="" pytest tests/test_kda.py tests/test_model.py
  tests/test_graph.py tests/test_step.py -q` -> **84 passed, 16 skipped**
  (skips are CUDA-only gates). Additional loops/scan/config: 81 passed, 4 skipped.
- New tests: KDA conv carry forward/grad parity (`test_kda.py:820`); KDA+GQA+AttnRes
  sleep carry matches full window forward/grads (`test_model.py:636`); chunk
  checkpoint parity and detach forward invariance (`test_model.py:664`).
- `ruff check`/`ruff format --check` on touched files: clean. `mypy src`: only
  pre-existing `model/msa2.py` errors from another agent's WIP; our files clean.

### GPU gates (a,b,c) — blocked at write time

`flock /tmp/opencode/gpu_opt.lock` is held continuously by the MSA2 screen
orchestrator (`/tmp/opencode/msa2_screen/run_all.sh`, 6x4000-step runs, ~40 min)
since 18:57; `research/longctx/parity_32k.py` and gate (b)/(c) script
`/tmp/opencode/run_longctx_gates.sh` are queued on the same lock. No GPU numbers
were fabricated; rerun `flock /tmp/opencode/gpu_opt.lock bash -c
'bash /tmp/opencode/run_longctx_gates.sh'` once the lock is free.

## 4. 128k MSA2 state-passing (2026-12-31)

Config: `research/longctx/650m_moe_latent_seq128k.toml` (`seq_len=131072`,
`sleep_chunks=64`, chunk=2048, `pack_docs=1`, `attn_pattern=["kda","kda","msa2"]`
(10 KDA + 5 MSA2), `gqa_window=0`, `moe_capacity=64`, `eval_batches=1`,
`cuda_graph=false`). `cuda_graph` is refused by `graph.py:137` for sleep_chunks>1;
the sleep path is eager.

Carry choice: **(b) global shared-KV + pooled index-key cache per MSA2 layer**
(`msa2.py:2654`). Each layer owns `[b, max_seq, 256]` bf16 rotated shared KV
(67 MB/layer, 335 MB for 5 layers) and `[b, max_seq/4, 64]` bf16 pooled index
keys (4 MB/layer); chunk `i` appends its keys at absolute RoPE positions
(`q_off`), scores all `<= qb_abs` blocks, and top-k selects across past chunks.
`Block._branch` passes `(c_view, kp_view)` (`block.py:431`), `model_loss.py:140`
flattens the two-tensor state and `config_validate.py:511` replaces the refusal
with checks (`sleep_detach=true`, `grad_checkpoint=true`, chunk%64==0). Past KV
slices are detached (truncated BPTT).

Memory fix: AttnRes `SharedCandidate` objects held tensor refs on mix autograd
contexts outside checkpoint saved-tensor hooks, pinning ~170 MB per chunk and
OOMing at 64 chunks (13.5 GiB before backward). Carry chunks now disable the
shared-slot accumulation (`model.py:1004-1012`, `:1266`), keeping plain
autograd accumulation inside the chunk checkpoint. Peak trainer memory at 128k
is 8.516 GiB (was >13.5 GiB OOM). 20-step stats: median 15.97 s/step
(8208 tok/s), mean 16.27 s/step, wall 338.6 s incl build+eval.

Gate (a): `parity_128k.py` dense 4096 full vs 2x2048 carry `hidden_max=0.0`;
128k chunked forward finite, 3.95 s, 2.43 GiB, states reach `(1,131072,256)` /
`(1,32768,64)` for MSA2 and `(1,20,64,64)` / `(1,3,1536)` for KDA. (A single
full 128k forward OOMs on 16 GiB; 8192 full-vs-chunk differs only from
shape-dependent bf16 GEMM rounding, while 4096 full vs 2x2048 is exact.)

Data: `data_check.py --shingle` train window = contiguous 64x2048 = 131072+1
tokens; eval_batch(0) tiles 131072 tokens, max 1 batch; 64-gram overlap train
vs heldout = 0 hits (32-gram 18 clustered short hits at one corpus area).

Gate (b,c) 200-step run (`research/longctx/EXP-MSA2-650M-650m_moe_latent_seq128k_200.json`):
median 15.753 s/step (mean 15.961, max 24.53), 8320 tok/s median, peak 8.521 GiB,
wall 3205.8 s (no ckpt save), finite loss/BPB; `msa2_fwd=262,144,000` (5 MSA2 layers x 200 steps x 131072 x 2).
Final heldout (1x131072): loss 8.714646, **BPB 2.739261**.
Comparison (same 200-step budget, same heldout contract):
128k MSA2 2.7393 vs 32k GQA 2.7035 vs 2048 GQA 2.6617
(also same-arch 2048 MSA2 2.6524 in a smaller-token-step config).
128k is +0.0357 BPB worse than 32k; quality parity not demonstrated.

Gate (d) final 2026-12-31 01:25: CPU `CUDA_VISIBLE_DEVICES="" pytest tests/test_msa2.py tests/test_model.py tests/test_graph.py -q` -> 51 passed, 19 skipped (CUDA-only); GPU pytest test_msa2/test_model/test_attnres_fused -> 53 passed; ruff check/format clean on touched files; mypy src: Success, 93 files. 32-gram hits decoded: Persian university-affiliation boilerplate around train 488.684M / heldout 4.4k; 64-gram 0.

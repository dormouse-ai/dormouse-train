# V3 M9 serve/eval optimizer audit (2026-12-13)

Scope: audit only, no code edits in `wt/v3-m9-serve`. CPU threads=2, GPU NOT_RUN
(no free GPU window claimed). Load at probe: 39.7/20 cores (<60 gate). Timings
are CPU proxies on a shared box, not tok/s; paired same-process ratios only.

## Baseline rows

| row | measured |
|---|---|
| LOC recount (code lines) | CORRECTION 2026-12-13 (supersedes the 608 / "total ≤617" branch-local code-lines count formerly here: decode 393 + serve 57 + bpb 119 + sft 39): integrated recount in `wt-v3` vs `1054289` (`git diff 1054289 --numstat`; old totals via `git show 1054289:<path>`, all-lines count) — decode 487→541 (57+/3−, net +54), serve_openai (src) 71→137 (77+/11−, net +66; "+88" would be 77+11 changed lines, not lines added), eval/bpb 138→138 (0/0), eval/sft 46→46 (0/0); 4-file subtotal 742→862 (+134/−14, net +120). `model.py` (+3 `checkpoint_id` only in M9 scope; rest M4-fix) is carried separately — see `research/WAVE1B-M9.md` correction 2026-12-13 |
| Per-token host syncs in decode loop | **zero verified**: no `.item()`/`.tolist()`/`bool(tensor)` in decode.py. Sites found: `decode.py:421` `.cpu().numpy().tobytes()` = 1 sync **per prefill_cached call** (key materialization, not per token); `capture()` `torch.cuda.synchronize()` ×3 = capture-time only; all `int(...)` sites are Python/config/shape ints |
| Implicit-sync avoidance | `_gqa_step` uses `index_select(self.pos)` (tensor index would sync via `__index__`); `_block_any` dispatches on `x.shape[1]` (host-known tuple, no sync); KDA alpha-clamp flag never read on the step path (unlike `KDA.run`) |
| Cache hit-path copies | `_restore` device-side only: per (pass,block) KDA 2×`copy_`, GQA `zero_()` full pool + 2 slice copies, `pos.fill_`/`token.copy_`. No sync. Waste: GQA `zero_()` is O(max_seq) per state although only `:length` is copied and `_gqa_step` masks by `pos` (see queue #3) |
| Lookup key copies | `lookup` slices `id_bytes[:length*8]` per probe: host byte copies sum to O(seq²/block) — trivial at 192 tok, ~4 MB at 8192 tok/block64 |
| Snapshot clone cost | per boundary: KDA const-size clones + GQA slices O(boundary). Stored bytes for one prompt ≈ sum of boundaries ≈ O(seq²/(2·block))·KV-bytes-per-token (measured tiny fixture: 3 entries @64/128/192 = 27,264 B) — quadratic duplication vs vLLM's shared block pool |
| Microbench (tiny 2L/d16 CPU fp32, 192-tok prompt) | cold `prefill_cached` 1.01 s (n=1, hit=0: 1 window(64) + 128 per-token steps); warm median 0.42 s (hit=128: restore + 64 steps); greedy-16 ≈ 0.06 s both. Ratio ~2.4× on prefill_cached, load-noisy (range 0.25–0.94 s), CPU proxy only |

## Suffix recompute cost (packed_hist dropped) — formula

Let C_step = one `_step` (all passes×blocks, 1 token), C_win(n) = one window
forward over n tokens, hit = h (block boundary), seq = s.

- Cold `prefill`: C_win(tiled head) + (s mod tile)·C_step
- Cache miss (ours): C_win(min(block, tiled head)) + (s − min(block,head))·C_step
  + Σ snapshot clones at crossings. Note: miss is far slower than cold prefill
  for large s because only the first block runs as a window.
- Cache hit: C_restore + (s − h)·C_step + Σ clones at crossings after h.
- Divergence at token p: h = largest stored boundary ≤ p; waste vs radix-optimal
  is < block tokens (≤63 @64) recomputed from the shared-but-unaligned tail.
- Dirty-tree design (not in M9): suffix in 64-token chunks via carried-state
  `packed_hist` KDA + `attend_from` ≈ C_win chunks (bit-parity on CPU fixture).
  Restoring it needs the `kda.py` `_project(packed_hist)` change — out of M9 scope.

## Queue (ranked, vs vLLM/SGLang references)

1. **Snapshot duplication is O(seq²/block); adopt block-pool sharing (vLLM).**
   vLLM stores each KV block once in a pool, hashed by (parent hash, block tokens,
   extra keys), refcounted, LRU-evicted from a free queue. Ours clones full GQA
   slices per boundary: effective cache capacity shrinks quadratically in prompt
   length. Fix sketch: store per-block KV pages + one KDA (S,conv) per boundary
   (KDA state is length-independent, so only GQA needs paging). Expected gain:
   entries per prompt stay O(seq/block) pages but bytes O(seq), not O(seq²/block).
2. **Suffix recompute per-token (packed_hist dropped).** Partial hits pay
   (s−h) full steps. At the INFERENCE-EFF transcript workload, hit≈61.5% of
   prompt tokens @block64 → ~38.5% of tokens re-stepped per turn; on GPU that is
   the dominant cache cost (INFERENCE-EFF measured 1.08× real-turn win for this
   reason + GEMM width). Fix: port dirty `packed_hist` into `kda.py` (one module
   outside M9) + chunk-resume in decode; keeps API and ownership unchanged.
3. **`_restore` GQA `zero_()` is redundant work.** `_gqa_step` masks keys > pos
   and writes at pos before reading, so stale pool entries beyond `length` are
   never attended. Dropping `zero_()` saves O(max_seq) writes per GQA state per
   restore (8 MB/state at max_seq=8192, hd64, fp32, n_kv=2). Verify no other
   reader of the pool (pyramid/debug paths) before removing.
4. **Block size 64 vs 16/32.** INFERENCE-EFF (measured, transcript workload):
   @64 hit 61.5% prompt tokens, @128 53.0%, @256 38.6%; system prompt 122 tok +
   first-turn shared 129 tok means @64 captures a 128 boundary, @256 captures
   none. Extrapolating downward (no new claim): @32 would also capture the
   96 boundary (+≤32 tokens/turn vs @64 in the worst alignment) at 2× snapshot
   entries, 2× lookup probes, 2× clone traffic; @16 worse overhead again.
   vLLM defaults are finer (16) because its per-block cost is a hash + refcount,
   not a clone. For ours, 64 stays right until queue #1 lands; revisit after.
5. **Lookup key-copy O(seq²/block).** Replace raw-byte keys with incremental
   chained hashes (vLLM: hash(parent, block tokens)) + exact-bytes verify on a
   hit probe if collision-freedom must stay absolute. Saves host copies, costs a
   collision argument; lower priority than #1/#2.
6. **Serve handler overhead: negligible, no queue.** `chat_completion` per
   request: O(n_prompt) host `int()` conversions on already-host lists, one
   model call, dict build. No tensor syncs; JSON/transport live in the tools
   duplicate. Nothing to optimize at this layer.
7. **C++ verdict carried forward.** Local reference trees: vLLM/SGLang/
   dorm-runtime NONE FOUND (find); dormouse-kernels (Apache-2.0) is Python/Triton
   with no .cu/.cpp decode path. Stay Python/Triton + CUDA-graph capture; the
   decode step is launch-bound on GPU and the graph already collapses it.
   GPU speed protocol NOT_RUN (no verified free GPU window).

## Verdict

AUDIT-DONE-QUEUED. No code changed. Top leverage: #1 block-pool snapshots and
#2 packed_hist chunk-resume (both need files outside M9's edit scope); #3 is a
one-line removal pending a pool-reader check. Block 64 remains correct for the
clone-based design; finer blocks only pay off after #1.

## edit pass #3 (2026-12-13) — restore `zero_()` DROPPED

Reader audit (all `st.k`/`st.v` read sites, wt/v3-m9-serve src):

| reader | guard / why stale tail is safe |
|---|---|
| decode.py `_gqa_step` scores+value matmuls (full pool) | additive mask: `keys <= pos` → 0 else −1e30, softmax after; position `pos` itself is written by `index_copy_` before the read. Finite stale scores are annihilated by the mask |
| decode.py `_snapshot` | clones only `[:, :, :length]` — never reads ≥ length |
| decode.py `_restore` validation (`ok`) | shapes/device/dtype only, no data read |
| decode.py `_block_window` (fresh) | writes `[:, :, :seq]`, never reads pool; cold-miss path is zeroed by `_zero_states` before it |
| anywhere else in src | none: `_GQAState` referenced only in decode.py; `block.py:297 attend_from` takes a caller-supplied kv tuple, never the session pool; `train/graph.py _restore_in_place` is unrelated |

Probe (tiny CPU, poison applied to pool tail after restore, fixture-only):
finite garbage ×1e3, ×1e4 and const 1e30 → argmax == cold, maxdiff 4.768e-07
(identical to unpoisoned cache path). NaN tail breaks (`finite=False`) — but the
no-restore control (poison pool, plain step) breaks identically: NaN score +
mask stays NaN, and 0·NaN enters the value mix. That fragility is a pre-existing
property of `_gqa_step`'s full-pool matmul + additive mask, invariant under the
pool-finiteness that every writer maintains (projections of finite hidden
states); `zero_()` in restore only sanitized at restore time and was never the
load-bearing guard. Verdict: redundancy proved for all reachable (finite)
stale; `st.k.zero_()/st.v.zero_()` removed from `_restore`, slice copy kept.

Restore microbench (max_seq=8192 pool, tiny model, load≈33, CPU proxy):
median 6.44 ms before → 0.056–0.069 ms after (separate processes; treat the
ratio cautiously under shared-box load — the removed work is 2×
[1,n_kv,8192,head_dim] writes per GQA state per restore). Tests: decode8 +
bpb17 + sft2 = 27 passed, KV-cache 2, serve 37, format_head 7 (ruff/mypy
clean; decode LOC 409→408 on that branch — superseded 2026-12-13 by the integrated recount vs `1054289` above: decode 487→541, 57+/3−, net +54). Queue #1/#2/#4/#5 unchanged.

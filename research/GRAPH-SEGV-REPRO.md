# GRAPH-SEGV-REPRO: pure-torch hunt for the cuGraphLaunch SIGSEGV

2026-12-14. Script: `train/tools/graph_segv_repro.py` (stdlib + torch only, no dormouse imports).
Target: the segfault in `libcuda cuGraphLaunch` on replay of a SECOND captured graph (no dormouse
frame, 6/6 on both cards, tiny model fine).

## Verdict

**Not reproduced in pure torch.** 10/10 knob variants survived 20/20 capture/replay cycles, plus
two larger-footprint stress runs. The crash therefore needs dormouse-specific state (the custom
fp4 dx op and/or graph ownership in `train/graph.py`), not the driver, allocator, pool or capture
mode. Hand back to the `graph.py` owner.

## Environment

- GPU: RTX 5060 Ti, sm_120, CUDA_VISIBLE_DEVICES=1 (GPU 0 had 8933 MiB in use, left untouched;
  GPU 1 had 648 MiB in use, below the 2 GiB limit).
- torch 2.15.0+cu132, CUDA 13.2, Python 3.15, threads capped at 2 (`OMP/MKL_NUM_THREADS=2`,
  `torch.set_num_threads(2)`).

## Workload (pure torch)

12 transformer blocks (d_model 768, 12 heads, seq 2048, batch 1, vocab 8192, bf16 default):
LayerNorm -> fused QKV -> `scaled_dot_product_attention` -> proj -> MLP(4d, GELU), final norm +
LM head, cross-entropy, backward, `AdamW(capturable=True)`. Warmup 3 steps on a side stream, then
per cycle: capture graph1, capture graph2, replay, delete both graphs, gc.collect + empty_cache.
Replay (alternate order): `(g1, g2)` x8 then `g1`; `g1x50` order: `g1` x50, `g2`, `g1`.

## Matrix (20 cycles each, full size)

Command: `.venv/bin/python tools/graph_segv_repro.py --matrix`

| variant | overrides | status |
|---|---|---|
| base: separate pools | - | SURVIVED 20/20 |
| a: shared pool | `pool=shared` | SURVIVED 20/20 |
| a: pool=None | `pool=none` | SURVIVED 20/20 |
| b: gc+synchronize+empty_cache between captures | `cleanup=gc` | SURVIVED 20/20 |
| c: capture_error_mode=global | - | SURVIVED 20/20 |
| c: capture_error_mode=thread_local | - | SURVIVED 20/20 |
| d: keep_graph=1 + gc/del | `keep_graph=1, cleanup=gc` | SURVIVED 20/20 |
| e: expandable_segments=True | `expandable=1` | SURVIVED 20/20 |
| f: replay order g1 x50 | `order=g1x50` | SURVIVED 20/20 |
| g: replay g1 x4 before capturing g2 | `interleave=1` | SURVIVED 20/20 |

Measured pool semantics (torch 2.15): shared pool adds +0 MiB to graph2's pool; separate pools and
`pool=None` each add a full private pool (+776 MiB at base size). `pool=None` is NOT a shared
default pool in this build.

## Stress probes (20 cycles, base knobs)

| probe | graph pool each | peak reserved | status |
|---|---|---|---|
| batch 4, bf16 | 2836 MiB | 6578 MiB | SURVIVED 20/20 |
| batch 1, fp32 | 1472 MiB | 4556 MiB | SURVIVED 20/20 |

## Minimal crashing case

None. No pure-torch section crashed, so there is nothing to minimize.

## Surviving workaround

Not applicable at the pure-torch level: every configuration tested survives, so no knob is
"the fix". The workaround must live in dormouse.

## Recommendation

1. Hand the bug to the `graph.py` owner (and the fp4 kernel owner): a segfault inside
   `cuGraphLaunch` with no dormouse frame, 6/6 on both cards, is consistent with an exec graph
   holding a stale kernel/module or workspace pointer after a second capture, not with a driver,
   allocator or capture-mode bug -- all of those survived here for 20/20 cycles.
2. Check what the custom op owns across captures: Triton kernel module lifetime, static
   workspace tensors, cached code buffers, any tensor freed or re-created between capture and
   replay of the second graph.
3. Keep the F4 split capture (forward captured, dx differentiated eagerly; see
   `wt-v3/research/refute-artifacts/test_fp4dx_split.py.txt`) as the working mitigation.
4. Add a dormouse-level regression test that captures two graphs in one process, replays both
   (g1, g2, g1), and runs 20 cycles on the card; pure torch is green, so such a test would isolate
   the dormouse-specific trigger.

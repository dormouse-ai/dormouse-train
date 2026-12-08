# Two papers behind "MSA2" and "Sub Quant savada"

2026-12-08. Resolved names, mechanisms, numbers, and what they cost in our 400M / 4M shape.

## Name resolution

| heard | resolved | status |
|---|---|---|
| "MSA2" | **MiniMax Sparse Attention 2**, arXiv:2612.07395v1, MiniMax et al., 4 Dec 2026 | exact match, read |
| "Sub Quant savada" | **SubQ** (Subquadratic AI), *SubQ-1.1-Small Technical Report*, subq.ai, May 2026 | **no arXiv ID, no disclosed mechanism** |
| nearest arXiv paper on the same idea | *Subquadratic Attention with a Hierarchical Tree-Structured Indexer* (**ZHA**), arXiv:2610.42112v2, Zyphra, 30 Oct 2026 | read; **not** SubQ |

SubQ's report states: "The mechanism by which SSA meets these requirements is outside the scope of this report." It is a model card, not a paper. No weights, no peer review, one run per benchmark. ZHA is the only arXiv paper in that class that states a mechanism, so it is the one costed below.

## Table

| | MSA2 (2612.07395) | ZHA (2610.42112) |
|---|---|---|
| **mechanism** | two branches. Main: shared-KV MQA, 128 query heads, one cached vector d=256 (64 rotary + 192 value). Index: 16 index heads, one key head d=128; learned Softmax Pool merges 4 index keys into 1; block score = max over heads and windows; top-k blocks, k=128 × 16 tokens = 2048 attended. 2-layer lookahead feeds layer n's indexer from layer n−2, so scoring and KV fetch leave the critical path | tree over KV. Each node summarises C children as an attention-weighted sum of keys w.r.t. R learned reference queries (max over R tangents ≈ log-sum-exp of the chunk), plus bias. Routing: top-p at each level, descend, union of leaves = exact attention set. Leaves are raw KV; state grows sublinearly, never fixed |
| **memory** | KV per token per layer 4× smaller than M3; 512 elements/token/layer in ablations | full leaf KV retained; tree adds ≈ KV/(C−1) |
| **speed** | 3.98× / 1.54× vs MSA in BF16 fwd/bwd; 4.48× / 8.00× in FP8 prefill/decode. But indexer = 66% of prefill at 1008K (268 of 406 ms) | modeled only: faster than dense at ~48K, than MSA at ~0.48M; 373–417× dense and 52–58× MSA at 1e9 (L5). No measured wall clock |
| **accuracy** | RULER-128K multi-key 99.8% after lookahead switch. **4× key pooling: single-token NIAH at 128K falls 97.2% → 68.2%, with a 4-token periodic ripple** | Qwen3.6-35B-A3B: within noise of dense except RULER-13 93.3 vs 96.0, at 1–6% of KV. LongBench v2: +12.7 pts over MSA at 1.1% of decode keys |
| **training cost** | architecture change (MQA d=256, FP8, KL indexer) + custom kernels + context-parallel system. Not bolt-on; needs pretraining or heavy CPT | 1B tokens KL, backbone frozen, only R reference queries learned. Cheapest conversion in either paper |

SubQ's own numbers, unverifiable by us: 99.12 RULER-128K, NIAH 100/100/98/98 at 1M/2M/6M/12M, 64.5× attention FLOPs at 1M, 56× vs FlashAttention-2 at 1M.

## Does either fix our 6/8 at 256k?

Neither fixes it, and neither is the cause we assumed. Our 2 MB is not too small in token terms: at 32 B per 64-dim 4-bit key it holds ~65k keys, 25% of 256k. The loss is **merging keys before scoring**, plus k=4 per level.

MSA2 proves this on its own indexer: pooling 4 keys costs 29 points of single-token retrieval at 128K, while scoring raw keys and taking the **max over heads** is lossless. ZHA's router keeps 80% of dense attention mass while reading 0.44% of 16-key chunks on single-needle RULER — selection precision, not storage, is the binding constraint. ZHA also states plainly that adaptive top-p is impossible for a fixed top-K, which is our k=4.

So the fixing claim, if any: **score maximally over heads on unmerged (or much finer) keys, and let the budget vary per query** — not a bigger state. Implementing that means keeping leaves.

## Arithmetic at 400M dense, 4M context

Assume 24 layers, GQA 4 KV heads × 64 dims, fp16 K+V: 1 KB/token/layer → 24 KB/token → **96 GB at 4M**. FP8: 48 GB. MSA2's shape (one d=256 vector, FP8): ~11 KB/token → **43 GB**. We claim 2 MB, i.e. 0.5 B/token — a **24,000–48,000× gap**.

- **ZHA router only**: C=8, L=5, p=0.75 → ~736 scored nodes per level × 5 × 64 dims ≈ 0.24 MFLOP/token/layer, ~20× our 0.011 MFLOP, ~4000× under full attention. Tree ≈ 570k extra keys ≈ 18 MB. Feasible; the KV is not.
- **MSA2 indexer at 4M**: 262k 16-token blocks × 16 heads × 128 dims ≈ 1.07 GFLOP/token/layer, ~0.27 GFLOP after 4× pooling. That is 12–50% of full attention for indexing alone. Out on arithmetic, before schedule.

## Verdict

- **Before 11 Dec: neither.** ZHA's 1B-token distillation is ~4.6 days at our 2534 tok/s, and its leaf KV does not fit the demo box. MSA2 needs a different main branch and FP8 kernels.
- **After 11 Dec**: ZHA is the paper to copy, because it is the learned version of our pyramid and its ablation says where we fail. Adopt the router and top-p; keep our state fixed by capping leaves, or accept tens of GB and drop the 2 MB claim.
- **This week, no paper needed**: raise per-level k from 4 to 8–16 and stop merging one level earlier. Costs single-digit MB, no training, testable on the existing 256k NIAH in an afternoon.

## Read

- arXiv:2612.07395v1 — MiniMax Sparse Attention 2 (full text, incl. Appendix F).
- arXiv:2610.42112v2 — Subquadratic Attention with a Hierarchical Tree-Structured Indexer (full text).
- subq.ai/docs/subq-1-1-small-model-card.pdf — SubQ-1.1-Small Technical Report (mechanism undisclosed).

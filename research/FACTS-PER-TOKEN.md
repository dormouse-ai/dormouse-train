# Facts per training token: the store wins 17×, but only when the corpus is large

2026-12-09. The store answers 1,000 facts it never trained on at **17× fewer training
tokens** than gradient memorisation in a 20,000-fact corpus. The same-recipe robustness
run gives 26×. If G is trained on the 1,000 queried facts alone, G wins in 8,193 tokens.
The advantage is the corpus/query ratio, not a per-fact magic.

## Measured

Model: d=256, 2 blocks, GQA 4 query / 2 KV heads, head_dim 64, d_ffn 8192, 255-token
sequences (85 facts × `[entity, relation, query]`), 15.06M parameters (G) / 15.13M (S).
Same seed, data order, LR 1e-3, AdamW, bf16, batch 4 (G) / 2 (S). 20,000 facts over
2,000 entities × 20 relations and 2,048 values; 19,000 train, 1,000 eval with disjoint
pairs. The store is `coded_facts.CodedFacts`: exact `(entity, relation)` index, no
nearest match. The value embedding is tied to the output head, the read projection is
the identity, the gate starts at 0.5. The read result is injected at the query position.

| arm | tokens to 50% on the 1,000 eval facts | tokens/s | wall |
|---|---:|---:|---:|
| **G, full 20k corpus, warmup 10** | **411,400** | 31,900 | 14 s (450k run) |
| **S, copy-init read, warmup 10** | **24,001** | 7,650 | 26 s at 200k + 30 s store build |
| G, full 20k corpus, warmup 20 | 319,195 | 31,600 | 13 s |
| S, copy-init read, warmup 20 | 12,478 | 6,395 | 16 s + store build |
| S, random-init read (ablation) | 101,029 | 7,781 | 26 s |
| G, trained on the 1k only | 8,193 | 39,459 | 25 s |
| G, 19k only, evaluated on 1k | never (0/1000 at 500k) | 36,463 | 14 s |

**Ratio, same recipe (warmup 10): 411,400 / 24,001 = 17.1×.** Warmup 20: 319,195 /
12,478 = 25.6×. Conservative: **17×**. At N_G50/10 = 41k, S is 100%. At the 10,200-token
checkpoint, the first above N_G50/100 = 4.1k, S is 6.7%. The ratio is between 10× and
100×, measured 17×.

## Controls

- **S-shuffled**: 0.2% accuracy against the true values, but **99.9% match to the shuffled
  values**. The model reads the store and copies whatever is written. If the store were
  ignored, this number would not follow the permutation.
- **S gate=0**: 0.1%. Zeroing the injection collapses the answer. The weights do not hold
  the 1,000 eval facts; the G no-eval control is 0/1000 at 500k.
- **New relation / new pair**: 0.0% (0/1000), `read_ok=false`. A missing key is a miss,
  not a guess. This is storage, not knowledge.
- **Leak**: the value token is in the prompt **0/1000**. The prompt is
  `[entity, relation, query]`; the value is never an input token.
- **Read fires**: 63,000 `keystore_read` and 22,000 `keystore_write` in the copy-init run.
- **Gate**: a learned scalar, 0.50 → 0.94 (warmup 10) / 0.58 (warmup 20). Per-fact
  variance is 0 because every query needs the store. It is not pinned open or closed;
  the gate-0 ablation is the load-bearing check. If "not pinned" requires per-fact
  variation, this sub-gate is partial.

## The boundary

G trained on exactly the 1,000 eval facts reaches 50% in **8,193 tokens**, 2.9× sooner
than S (24,001). The store's interface costs ~24k tokens; its marginal cost per fact is
zero. At 20,000 facts the store is 17× cheaper; at 1,000 facts it loses. The 870× data-gap
claim does not follow: the store replaces per-fact gradient cost, not the language
pretrain.

## Caveats

- One seed per arm. The G curve is warmup-sensitive (17.1× vs 25.6×), so the ratio is
  17-26×, not a precise constant.
- The store's addressing is given by the prompt ids; this measures the read/copy
  interface, not learned retrieval.
- Values are one token; free-running is one greedy step at the query. Multi-token values
  would add a decode loop.
- The 1,000 eval facts are in G's corpus by construction; that is the cost being
  measured. G trained without them is 0/1000.

## Cost and GPU state

Total measured GPU time for the sweep: **0.10 GPU-hours** (about 6 minutes). The headline
G run is 107 s (0.030 h); the S run is 26 s (0.007 h) plus a 30 s store build. Free GPU
memory before each launch was 2.9-4.8 GiB (lowest 2,962 MiB on the 400k warmup-20 run).
No launch OOM'd. The 41-hour `runs/train138m` pretrain (PID 1355574) stayed alive and was
not touched.

## Artifacts

`tools/fact_store_experiment.py`, `tools/fact_store_analyze.py`,
`runs/fact_store/{g450k_w10,g400k_w20,s_copyinit,s_copyinit_w20,s200k,g_narrow_fine,g_noeval}/`,
`runs/fact_store/summary.json`, `runs/train138m/` untouched.

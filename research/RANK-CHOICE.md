# TSCT factor rank choice — audit + matched-parameter sweep (2026-12-11)

1-seed screening only. No production source edited. Sweep ran on RTX 5070 Ti
after the tape GPU queue (copy/reverse c160+c256, ~1.2 GiB compute apps)
drained; no tape process was alive during the sweep (launch 17:03, arms
17:03–17:08 +03).

## 1. Audit: where rank actually lives (contradiction resolved)

Both prior claims are true, for different configs. `ffn_tsct_rank` is **alive
in the production dense path and silently dead in the MoE path**.

Production config (`configs/production.toml`): `embed_rank = 128` (:8),
`d_ffn = 3072` (:14), `ffn_tsct_rank = 256` (:28); `moe_experts` and
`memory_ffn_rows` unset → defaults 0 (`src/dormouse_train/config.py:122`,
`:111`). `factor_bits` unset → 2 (`config.py:89`).

Forward-path threading (dense branch):

- `model/block.py:175-181` — no MoE → `SwiGLU(..., rank=config.ffn_tsct_rank)`.
- `model/block.py:98-100` — gate/up/down via `tsct.project(d_model, d_ffn, rank)`.
- `model/tsct.py:180-184` — `rank=0` → dense `nn.Linear`; `rank>0` → `FactorLinear`
  (`u[in,rank]`, `v[rank,out]`, `tsct.py:77-78`).
- `model/block.py:211-213` — `weight_qat="ternary_native"` →
  `tsct.native_ternarize(self, bits=config.factor_bits)` swaps every
  `FactorLinear` to `NativeFactorLinear` (`tsct.py:187-206`).

Dead branch (the 191M shape): `model/block.py:162-173` — `moe_experts>0` →
`MoEFFN(...)` with **no rank argument**; `MoEFFN.__init__` has no rank
parameter (`model/moe.py:37-49`) and builds both SwiGLUs bare
(`model/moe.py:65-68`: `SwiGLU(d_model, d_ffn, act=act, write_std=...)`,
rank defaults 0 at `block.py:83`). So with `moe_experts=1` (train138m/cont_v1,
`research/NEXT-MODEL-ARCH.md:23-31`) any `ffn_tsct_rank` value is inert;
threading 128 there needs the P2 code change that doc specifies. The
synthesis's "no config sets 128" also checks out: `grep "ffn_tsct_rank = 128"
configs/` → 0 hits (values present: 0, 256, 512, 640). The memory-FFN replace
branch (`block.py:198-208`) likewise discards the ranked base.

Block 0 caveat: `hi_precision_blocks=1` builds block 0 from an
`int4_native` copy (`model/model.py:249-254`), so its attention linears are
INT4 (`block.py:220`) while its FFN factors still swap at `factor_bits=2`
(`block.py:221`). The `factor_bits=4` pin (`config_validate.py:661-670`)
only fires for a top-level `int4_native` config, not this wide copy —
confirmed on the built model: all 9 factors read bits=2.

Embedding: `model/model.py:268-270` — `embed_rank>0` →
`FactoredEmbedding(vocab, embed_rank, d_model)` + tied `FactoredHead`
(no own params, `model/embed.py:62-73`); `a[vocab,rank]`, `b[rank,d_model]`
(`embed.py:44-47`). Built after the blocks ternarise and never swapped, so
embedding factors train dense — only their *export accounting* charges
4 bits (`model/bits.py:94,113`).

Built production model (CPU, `DormouseModel(load_config(production.toml).model)`),
17,778,607 trainable, partition sums exactly:

| group | params | detail |
|---|---:|---|
| FFN factors (`blocks.*.mlp.{gate,up,down}`) | 8,847,378 | 9× `NativeFactorLinear` rank **256**, bits **2**, 983,040 u+v each + 18 scalar scales |
| Factored embedding | 4,292,608 | `a[32768,128]` 4,194,304 + `b[128,768]` 98,304 |
| Attention (all blocks) | 3,035,805 | ternary_native (block 0 attn INT4) |
| DeltaExperts (`experts`) | 1,597,440 | `delta_experts=32, delta_rank=32` |
| Norms (blocks 4,608 + final 768) | 5,376 | |

Counterfactual builds: `MoEFFN(768,3072,experts=1,...)` = 14,156,544 params,
**0** FactorLinear modules. `SwiGLU(768,3072)` = 7,077,888 (rank 0) vs
2,949,120 (rank 256), 3 FactorLinear.

## 2. Rank sweep at matched parameters

Recipe: production pretrain config verbatim except `ffn_tsct_rank`,
`d_ffn`, `out`, `eval_every=200` (diff-verified identical otherwise):
seed 7, lr 6.25e-5 WSD warmup 1% (`--steps 800` budget), batch 1 × seq 2048 ×
pack 4 = 8,192 tok/step, 800 steps = 6,553,600 tokens, same
`data-token-hard15` train/heldout streams, `eval_batches=8`,
`weight_qat=ternary_native`, `factor_bits=2`, `lowbit_mode=off`,
`cuda_graph=true` (journal `graph_replay=800`, `ternary_ste_bwd=32000` every
arm — factors really trained), grad checkpoint on.

Matching equation, per block: factor params `3·r·(d_model + d_ffn)`, set equal
to production `3·256·(768+3072) = 2,949,120`. Scales are per-factor scalars
(r-independent), so totals match exactly. Solved widths verified by real
CPU builds (not hand arithmetic):

| rank | d_ffn | built trainable | Δ vs target | export MB* |
|---:|---:|---:|---:|---:|
| 64 | 14,592 | 17,778,607 | 0 (+0.000%) | 8.542 |
| 128 | 6,912 | 17,778,607 | 0 (+0.000%) | 8.542 |
| 256 | 3,072 | 17,778,607 | 0 (+0.000%) | 8.542 |
| 512 | 1,152 | 17,778,607 | 0 (+0.000%) | 8.542 |

\* `model/bits.py:108` formula as the trainer journals it (`trainer.py:294`:
ternary/factors 2 bits, factored embed 4 bits policy, ×1.03 scales). Buckets
identical across arms (ternary 3,052,544; low-rank 8,847,360; factored
4,292,608; other 1,586,095), so export size is arm-invariant at matched
params. Wide-corrected (block-0 attn 1,022,464 dense params at 4 bits instead
of 2): 8.806 MB, also identical across arms. Journal formula ignores the wide
block; report both numbers.

Held-out BPB (journal `eval`, `bpb`; journal step = done−1):

| arm | step 200 | step 400 | step 600 | step 800 | bpb_avg@800 | tok/s journal median | wall tok/s | peak GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r64 | 2.8524 | 2.5793 | 2.3301 | 2.2460 | 2.3059 | 99,103 | 78,959 (83 s) | 1.826 |
| r128 | 2.8389 | 2.5767 | 2.3099 | 2.2169 | 2.2847 | 114,642 | 88,562 (74 s) | 1.244 |
| r256 | 2.8117 | 2.5772 | 2.3029 | 2.2184 | 2.2826 | 123,545 | 92,304 (71 s) | 1.119 |
| r512 | 2.8194 | 2.5900 | 2.3040 | **2.2103** | 2.2754 | 128,125 | 96,376 (68 s) | 1.120 |

## 3. Verdict

Nominal best is r512 (2.2103 @800), but r128 (2.2169) and r256 (2.2184) sit
within 0.0081 BPB of it — inside the <0.01 tie band. **Tie among 128/256/512;
single seed, screening only — no winner claimed.** Per tie rule, recommend
**rank 128** (smaller of the tied set) pending 3-seed confirmation. r64 is
worse by 0.029–0.036 BPB and slowest (huge d_ffn elementwise cost) — ruled
out. At matched params, larger rank is *faster* (smaller `d_ffn`): if the
3-seed run confirms the tie, r512's +12% tok/s over r128 is a legitimate
reason to revisit; the smaller-rank default assumes the production-width
reading below.

Scope warning: this sweep holds *total params* fixed by moving `d_ffn`. It
does **not** license "set production `ffn_tsct_rank=128`, keep `d_ffn=3072`" —
that cuts FFN factors 8.85M → 4.42M and total to ~13.4M, a different model.
For the 191M MoE shape nothing here applies until `moe.py:65-68` passes
`rank=` (P2, already specified in NEXT-MODEL-ARCH §1.2).

## 4. Embedding rank (separate decision; audited, not swept)

Params = `rank·(vocab + 768)`:

| vocab | rank 64 | rank 128 (production) | rank 256 |
|---:|---:|---:|---:|
| 32,778 | 2,146,944 | 4,293,888 | 8,587,776 |
| 65,536 | 4,243,456 | 8,486,912 | 16,973,824 |

(production vocab 32,768 @128 = 4,292,608, built above.) Keep **128**: it is
the measured value at both vocabularies in every measured config; rank 64
saves 2.15M (32k) / 4.24M (64k) params but has no quality measurement behind
it, and rank 256 doubles the table for no measured gain. An embed-rank sweep
is its own experiment; do not bundle with the FFN decision.

## Commands

```
cd /home/sehaxe/dormouse2/train
uv run --no-sync python /tmp/opencode/rank_sweep/audit.py   # audit + param solving (CPU builds)
for r in 64 128 256 512; do uv run --no-sync python -m dormouse_train.cli plan --config runs/rank_sweep/r$r.toml; done
for r in 64 128 256 512; do uv run --no-sync python -m dormouse_train.cli train --config runs/rank_sweep/r$r.toml --steps 800; done
# journals: runs/rank_sweep/r{r}/run.jsonl  (kind=eval rows)
```

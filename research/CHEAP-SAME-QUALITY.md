# Cheap at same quality: quality-vs-cost frontier (2026-12-12)

Checkpoint: `runs/sft_posttrain_full_r2/ckpt.pt` step 3584, 193,498,557 params,
config `configs/sft_posttrain_full.toml`. Choice stated: full_r2 (not fix3
SFT-on-top) for clean base comparisons. Script: `tools/cheap_same_quality.py`,
raw rows: `research/cheap-same-quality.jsonl`. No src edits, no commit.

## World check first (determines every comparison below)

`weight_qat = "ternary_native"` (`sft_posttrain_full.toml:31`),
`hi_precision_blocks = 1` (:33), `lowbit_mode = "nvfp4"`. Blocks 1-11 forward
reads `scale * ternary_codes(shadow)` with a learnable per-matrix scale and a
global absmean threshold (`model/quant.py:3-7,90-104,189-207`); block 0 is
dense. There is no dense-trained twin. Measured proof: the bf16 shadow itself
scores loss 41.838 / BPB 16.602 on the protocol below vs native 2.625 / 1.042
(diag row `shadow_bf16`). The STE shadow is not an exportable function; QAT
adapters (trained scale, trained codes) bought the entire function. Therefore
fake-quants act on the EFFECTIVE weight (`scale*code` for blocks 1-11, the
plain weight for block 0), and `bf16_eff` (effective weights stored bf16) is
the dense reference. Post-hoc ternary of the shadow with the native global
threshold and trained scale is native by construction; per-row shadow ternary
was not measured (expected worse: per-row levels on an STE shadow).

Protocol (MEASURED rows): trainer gate_base protocol exactly, reduced width.
`eval/bpb.py:heldout_loss` (autocast off) on `TokenBin(base_heldout)`,
the `data-token-hard15/heldout.bin` stream the gate uses
(`train/trainer.py:333-342`, `train/gate.py:87-97`), batches=4 x batch=4 x
seq 1024 (first 16 windows; journal gate uses batches=8, so absolute BPB here
is a subset value, only paired Δ vs native is decision-grade). BPB divisor:
manifest `bytes_per_token = 3.63578`. Device CPU fp32, 12 threads, box load
68-106 (losses deterministic; walls are load noise). Embed.a/b, norms, biases,
conv weights never quantized; quantized set = block Linear weights only,
186,991,616 params (171,384,064 in blocks 1-11 + 15,607,552 in block 0). Agent cells: NOT measured (see Measurement status).

## 1. Weight quantization frontier (MEASURED, CPU)

| variant | ΔBPB vs native | export MB (arith*) | decode B/tok (arith, ESTIMATE) | SQNR dB | verdict |
|---|---:|---:|---:|---:|---|
| native ternary (production) | 0 (ref) | 87.08 (repo policy 51.04) | ~87 MB | — | production |
| bf16_eff (dense ref) | +0.000000 | 387.00 | ~387 MB | 369.9 | reference |
| int8 per-row (eff) | +0.002907 | 200.41 | ~200 MB | 50.7 | SAFE quality, dominated |
| int4 g64, blocks1-11 only | +0.000002 | 135.28 | ~135 MB | 157.3 | SAFE quality, dominated |
| ternary per-row, blocks1-11 | +0.000002 | 87.44 | ~87 MB | 147.6 | identity (=native) |
| int4 g64, all blocks | +0.212472 | 112.35 | ~112 MB | 32.4 | NO-GO |
| int4 g128, all blocks | +0.251995 | 109.45 | ~109 MB | 31.3 | NO-GO |
| ternary per-row, all blocks | +1.586001 | 60.16 | ~60 MB | 18.1 | NO-GO |
| shadow bf16 (diag, not a row) | +15.559953 | 387.00 | — | — | not a function |

*Arith: quantized params x bits/8 + fp16 scales + all other params at bf16.
Native uses blocks1-11 at 2 bits, block0 bf16. Repo policy
(`model/bits.py:file_size_mb`, weight_bits=2, factor_bits=2, embed_bits=4,
+3% overhead) puts native at 51.04 MB; the FAQ-consistent ratio vs bf16 dense
is 387/51 = 7.6x (`EFFICIENCY-BUDGET.md` ledger B1: 7.76x at 2.0625 bpp).
Decode tok/s per variant: ESTIMATE only. No fake-quant runtime kernel exists
in repo; the packed ternary read exists for native on CUDA batch-1 fp32
(`model/packed.py:94-106`), prior measured 241.8 tok/s graph decode is a
different checkpoint (`INFERENCE-EFF.md:29-30`); CPU eager decode measured
14.65 tok/s on fix3, same shape (`INFERENCE-EFF.md:19`). Batch-1 decode is
bandwidth-bound, so the arith bytes/tok column is the honest cost proxy:
native reads 4.4x fewer bytes/token than bf16_eff arith (7.6x repo policy).

Reading: blocks 1-11 requantize to int4 or per-row ternary at Δ≈0 (they are
already ternary: int4 absmax/7 maps {−s,0,+s} exactly; per-row RMS-matched
ternary of a ternary row is the identity, SQNR 148 dB = fp32 roundoff). ALL
measured damage in the all-block rows is block 0: the one dense hi-precision
block does not survive post-hoc int4 (Δ+0.21/+0.25) or post-hoc ternary
(Δ+1.59, smallest file, worst model). Int8 on effective weights is the only
genuine requantization loss (+0.0029 BPB, SQNR 50.7 dB) and it is dominated:
200 MB buys nothing native (87 MB arith / 51 MB repo) does not already give
at Δ=0. Its only niche is a runtime without the packed ternary path.

## 2. KV / prefix-cache cheapening (MEASURED previously, consolidated)

From `INFERENCE-EFF.md` (fix3, same architecture; CPU fp32, shared box):
exact-prefix cache at block 64 hits 61.5% of prompt tokens on the transcript
workload (5309 prompt tokens, 3 episodes, 12 turns). Arithmetic: 0.615 x 5309
= 3265 tokens not recomputed; 2044 tokens still prefilled. At measured cold
prefill 268-357 tok/s (512-1024 tok, CPU) that is ~9-12 s of CPU prefill
avoided per 3 episodes at ideal width. Measured same-process speedups:
repeat prompt 2.5-4.8x @512 tok, 9.2-12.1x @1024 tok; growing-episode turns
1.8-3.3x; real transcript turns only 1.08x total (35.2 s -> 32.7 s) because
the suffix must run in 64-token blocks for bit-parity
(`INFERENCE-EFF.md:79-90`). Bit-parity: exact on the small CPU model
(`torch.equal`), argmax agrees on all 12 real turns. GPU numbers: not
measured (no free window then; none now, see status). Cost multiplier on
agent workloads: prefill axis only, 1.08x measured real / up to 2.6x ideal
at 61.5% hit (1/(1-0.615)); decode untouched. This is currently the only
measured inference cheapening beyond the already-shipped ternary export.

## 3. Training-cost levers (no new runs)

| lever | cost saving | quality risk | evidence |
|---|---|---|---|
| vocab 64k fertility | x1.127 byte-compute (−11.25% tokens) | fertility ≠ BPB; no quality claim licensed | MEASURED `EFFICIENCY-BUDGET.md:72`, `TOKENIZER-FINALMIX.md:8-13` |
| fp4 fwd+bwd stack | x1.03 @8192, x1.075 @16384 (both-arm, whole-step) | FAILS gates: G2 ≥1.2x fail; 2000-step dw \|Δeval@1999\|=0.174 > 0.02 gate (dw-better direction, ctrl excursion contaminated, no cliff post-fix); GPU1 dw slower (13,873 vs 15,342 tok/s) | `SPEED-100K.md:116-158,676-746`; dw cliff fix proven at unit level (:568-674). The 2000-step rerun the brief called "running separately" is complete in that file. |
| dedup A/B | unmeasured; pool effect tiny: MinHash keep 99.18% of scanned chunks, near-dup 53/6453 | PENDING (×1.52 claim explicitly unverified, not banked) | `data-dedup-ab/stats.json`; no training journal under `runs/` (searched) |
| sparse MoE | none today (negative) | REFUTED locally at 191M: widened dense beats MoE by 0.4975 BPB@800, router grad 0; 16-expert top-2 −0.0011 BPB at x1.5-2 step time. Target ×2.55 fewer active FLOPs/token at ≥1B active PENDING pilot F1 | `EFFICIENCY-BUDGET.md:70`, `ARCH-BEST.md:109-111,437` |

Precision note on vocab: the ×1.127 is the banked evidence-only product;
pure-vocab part is ×1.052, the rest is corpus-match (`EFFICIENCY-BUDGET.md:72,126-133`).

## 4. Frontier table (consolidated)

| variant | ΔBPB vs bf16_eff | ΔBPB vs native | agent | export MB | train x | inference x |
|---|---:|---:|---|---:|---:|---:|
| native ternary | 0 | 0 | not measured here | 87.08 arith / 51.04 repo | 1.0 (QAT from step 0) | 1.0 (ref) |
| bf16_eff dense | 0 | 0 | not measured | 387.00 | 1.0 | 4.4x bytes/tok (est) |
| int8 per-row eff | +0.0029 | +0.0029 | not measured | 200.41 | 1.0 (post-hoc) | 2.3x bytes vs native (est) |
| int4/ternary hi-only | ~0 | ~0 | not measured | 135.28 / 87.44 | 1.0 | ≥ native bytes |
| int4 g64/g128 all | +0.212/+0.252 | same | not measured | 112.35/109.45 | 1.0 | NO-GO |
| ternary row all | +1.586 | same | not measured | 60.16 | 1.0 | NO-GO |
| prefix cache (prefill) | 0 by construction (parity) | 0 | transcripts only | — | — | prefill 1.08x real, ≤2.6x ideal @61.5% hit |
| vocab 64k (train) | PENDING (fertility only) | — | — | — | x1.127 fewer tok/byte | — |
| fp4 stack (train) | gate FAIL (see §3) | — | — | — | x1.03-1.075 speed measured | — |

## 5. Reconstruction-safe cheapening (QAT gap)

World: TRAINED with ternary QAT (`ternary_native`, above). The honest
post-hoc numbers are the effective-weight rows: requantizing the shipped
function to int8 costs +0.0029 BPB; to int4/ternary on blocks 1-11 costs
~0 because those blocks are already ternary. The catastrophic rows are
exactly the ones a dense-export pipeline would produce if it ignored the
architecture: quantizing block 0 post-hoc (int4 +0.21, ternary +1.59 BPB)
and exporting the STE shadow as dense (+15.56 BPB, not a model). So the
QAT gap for this checkpoint is not "ternary export without retraining"
(native export IS the trained function, Δ=0 vs bf16_eff); the gap that
would exist for a dense twin is unmeasurable here because no dense twin
exists, and the shadow row proves a dense twin cannot be recovered from
this checkpoint after the fact. Recommendation: keep native ternary
export; treat block 0 as untouchable dense; the remaining cheapening
axes are prefix-cache suffix width (inference) and vocab/fp4 gates
(training), not weight bits.

## Gates

SAFE-CHEAP (Δ≤0.01 BPB and ≥1.5x cheaper on some axis):
- Native ternary export vs bf16_eff dense: Δ=0.000000, 4.4x arith /
  7.6x repo-policy fewer bytes per token. Already the production format;
  listed because it is the frontier point every other row is dominated by.
- int8 per-row on effective weights vs bf16_eff: Δ+0.0029, 1.93x fewer
  bytes. Dominated by native on cost; only for runtimes lacking packed
  ternary. No measured kernel (ESTIMATE).
- Prefix cache on prefill: Δ=0 by parity construction, 1.08x measured
  real-turn total (≤2.6x ideal at 61.5% hit). CPU-measured, GPU pending.

RISKY (Δ 0.01-0.05): none measured in weight rows. (fp4-dw training Δ is
0.174 nats ≈ 0.069 BPB on its stream but dw-better/contaminated — filed
as PENDING gate fail in §3, not a weight-export risk.)

NO-GO (Δ>0.05):
- int4 g64/g128 all-block post-hoc export (+0.212/+0.252 BPB).
- Ternary per-row all-block post-hoc export (+1.586 BPB).
- Dense shadow export (+15.560 BPB; the shadow is not a function).
- Sparse MoE at 191M as a training cheapener (measured quality loss).

## Measurement status / commands / remaining

- Device: CPU only. GPU0 15.0-15.7 GiB used at 37-100% and GPU1 5.0-5.7 GiB
  at 100% at every poll (3x, whole session): no free window, nothing queued,
  nothing killed. Agent cells via `tools/agentic/evaluate.py` (3 tasks per
  variant) NOT run: GPU busy, and the script loads a ckpt path, so variant
  files at bf16 would cost 387 MB each against the 500 MB new-file budget.
  All rows above are therefore BPB-only, labelled.
- Walls (load-noisy, values only): 9 variant rows, 2931.9 s of eval wall in
  `research/cheap-same-quality.jsonl` (batches=4; native 421 s first row at
  load ~68, later rows 201-500 s as load swung 68-106).
- Commands:
  `uv run --no-sync python tools/cheap_same_quality.py --batches 4 --threads 12`
  (native), then `--variants bf16_eff int8_per_row int4_g128 int4_g64
  ternary_row`, then `--variants int4_g64_hi ternary_row_hi`.
- Remaining measurements for pending levers: (a) agent cells per variant in
  a GPU-free window or via in-process injection (needs evaluate.py refactor
  or ≤1 variant ckpt); (b) GPU decode tok/s for native packed path on THIS
  checkpoint (prior 241.8 tok/s is a different ckpt); (c) fp4 quality gate
  decision needs de-contaminated paired run or larger eval_batches
  (`SPEED-100K.md:738-746`), not taken here; (d) dedup A/B training journal
  does not exist yet in `runs/` — when it lands, re-measure ΔBPB at fixed
  tokens before banking any multiplier; (e) 8-batch gate-width BPB if the
  batches=4 subset Δs (+0.0029 int8) need gate-grade confirmation.
- New files: this report, `tools/cheap_same_quality.py` (12 KB),
  `research/cheap-same-quality.jsonl` (4 KB). Well under 500 MB.

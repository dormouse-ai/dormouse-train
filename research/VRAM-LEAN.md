# VRAM-lean training: Tier-2 economy engine — measured, blocked on two gates

**Date:** 2026-12-12. Code in `src/dormouse_train/optim/` (new: `galore.py`,
`ternarymaster.py`, `gradquant.py`; reference arms: `factored.py`,
`int8master.py`; offload fallback in `eightbit.py`), tests
`tests/test_eightbit_offload.py`, `tests/test_factored.py`,
`tests/test_int8master.py`. No commit. Tags: **MEASURED** this session,
**ESTIMATE** arithmetic from measured anchors.

## 0. Verdict

The Tier-2-only engine (GaLore projected states + codes-only ternary master
+ int8 gradients) is **BLOCKED, not adopted**: it fails two pre-declared
gates on synthetic measurement (GaLore loss delta +0.237 at step 200 vs the
+0.02 gate; ternary code agreement 76.7% at 800 shared-delta steps vs the
≥99% gate). Per the single-path rule there is no Tier-1 fallback inside the
engine: §8 names the binding constraints and the minimal fix iterations.
Tier-1 arms survive only as the external reference harness the gates measure
against. One measured Tier-2 component passes cleanly: int8 gradients with
stochastic rounding and no error feedback (loss delta +0.000002, rel. grad
error 1.16%). A second load-bearing finding is independent of tier:
int8-quantised `v` at `eps=1e-8` diverges on the synthetic gate
(loss 485,089 at step 200); `eps=1e-4` matches fp32 AdamW (0.0434 vs 0.0362).
The engine's GaLore default is now `eps=1e-4` (`galore.py`).

GPU1 (5060 Ti) was never free in the 10-minute poll (5,697 MiB held
throughout, util 7–100%, another training process; never killed), so every
GPU number below is **PENDING** with exact commands in §3.4. All results
here are CPU/synthetic, labelled as such.

## 1. Current-stack audit (where the bytes are today)

| component | B/param | allocated at | 191M | 600M | 3B |
|---|---|---|---|---|---|
| bf16 weights | 2.00 | model params, bf16 masters (`eightbit.py:412,420` SR write-back) | 0.36 GiB | 1.12 GiB | 5.59 GiB |
| bf16 grads | 2.00 | autograd `.grad` per trainable param | 0.36 | 1.12 | 5.59 |
| AdamW8Bit m+v int8 | 2.00 | `eightbit.py:111-112` (`_init_state`) | 0.36 | 1.12 | 5.59 |
| block scales fp32 | 0.004 | `eightbit.py:113-114` (2 per 2048 elems) | 0.001 | 0.002 | 0.011 |
| EMA shadow (if on) | 2.00 | `train/ema.py:61` flat per dtype on param device; built `trainer.py:223-228` | 0.36 | 1.12 | 5.59 |
| PerParamClip state | ~0.01 | `train/gradclip.py:85-90` per-tensor scalars + block max | ~0.002 | — | — |
| **static total (EMA on / off)** | **8.00 / 6.00** | | **1.43 / 1.07 GiB** | **4.47 / 3.35** | **22.4 / 16.8** |
| activations + ctx + graph buffers | — | checkpointed (`trainer.py:170,189`), 8,192 tok/step | 1.62 GiB meas. | held 1.62 (EST.) | held 1.62 (EST.) |
| batched-opt transients | — | `eightbit.py:47-52`: 16M-elem chunks ≈384 MiB fp32 | peak only | peak only | peak only |

Anchors verified against `research/SCALING-LADDER.md:39-41,71-77`
(191M peak 3.045 GiB = 1.426 GiB static(8) + 1.62 GiB overhead) and
`research/MOE3B.md:82-92` (2.876B monolithic 23.05 GiB vs 14.9 usable).

## 2. Tier-2 engine design (single path, no fallback flags in core)

One optimizer path: `GaLoreAdamW8Bit` (`optim/galore.py`) producing deltas
for `TernaryMaster` (`optim/ternarymaster.py`) on ternary matrices and
`Int8Master` on the rest, fed by `Int8GradQuantizer` (`optim/gradquant.py`,
stochastic rounding, error feedback **off** — §3.3). Storage hierarchy:
ternary/int8 codes are the bulk tier; fp8 is bulk float storage (GaLore
bases); bf16 only in the scale ledger; fp32 stored tensors: **none**
(fp32 lives in kernel registers during SVD/matmul/update only).

- **GaLore states**: for eligible 2-D matrices (decay group, ≥16384 elems,
  `cols > rank`, default rank 128) moments live in the top-`rank` right
  singular subspace of the gradient, int8 with bf16 block scales; the basis
  itself is stored e4m3. Re-projection every K=50 steps rebuilds the basis
  by SVD and **resets** projected moments (the known GaLore cost, measured
  in §3.1). Ineligible params (token table, norms, small) keep per-element
  int8 moments — that is the shape rule inside the one path, not a fallback
  stack.
- **Codes-only master**: ternary codes `{-1,0,+1}` + per-row bf16 scales
  (fixed at init) + int8 residue accumulator. Update rule (`ternarymaster.py`):
  `total = code*scale + delta + dequant(residue)`; stochastic-round
  `total/scale` to the nearest integer clamped to `{-1,0,1}`; re-quantise
  the remainder into the int8 residue. No bf16/fp32 weight shadow exists.
- **Int8 grads**: 2048-block stochastic rounding, 1.00 B/p held. Error
  feedback redesigned to an int8 residual measured *worse* than no feedback
  on iid grads (rel. err 1.62% vs 1.16%) at exactly bf16-gradient bytes
  (2.00 B/p) — dropped from the stack, kept in the module as the costed
  comparison.

## 3. Measurements (all CPU/synthetic; GPU pending §3.4)

### 3.1 Loss gates — synthetic regression, external reference = resident AdamW8Bit

Protocol: fit `y = X·W*` (4096×256, teacher 256×128), minibatch 32, lr 1e-3,
β=(0.9,0.999), **eps=1e-4 for every arm** (see eps finding below), same init
and batch sequence per arm; loss = full-data MSE. MEASURED
(`/tmp/opencode/bench_regression2.py`):

| arm | @100 | @200 | @800 | Δ@200 vs ref | gate |
|---|---|---|---|---|---|
| AdamW8Bit batched (external ref) | 0.20054 | 0.043389 | 2.07e-7 | — | — |
| Factored-v + int8 m (ref harness) | 0.17332 | 0.030137 | 1.81e-8 | **−0.0133** | ≤+0.02 ✓ |
| Factored-v, no momentum (ref) | 0.18690 | 0.037113 | 8.88e-8 | −0.0063 | ✓ |
| **GaLore r32 K50 (engine)** | 0.51002 | 0.280589 | — | **+0.237** | **✗ FAIL** |
| GaLore r32 K10 (engine) | 0.46838 | 0.206816 | — | +0.163 | ✗ FAIL |
| Adam8 + int8 grads SR, no EF | 0.20057 | 0.043391 | — | +0.000002 | ✓ |
| Adam8 + int8 grads SR + EF-int8 | 0.20058 | 0.043392 | — | +0.000002 | ✓ (bytes 2×, dropped) |

Honest readings: (a) the synthetic teacher is a full-rank Gaussian matrix —
its gradient subspace rotates freely, the worst case for a rank-32
projection (25% of 128 cols); real-shape rank 128 on 768 cols is 17%, the
same order, so this cannot be waved away as a synthetic artifact without a
real-shape run. (b) Resetting moments at every re-projection is part of the
measured cost. (c) Factored-v *beats* the reference here because fp32
row/col second moments cannot collapse per-element — see eps finding.

**eps finding (MEASURED, load-bearing):** resident AdamW8Bit at eps=1e-8
diverges on this gate (loss 700 @50 → 485,089 @200) while fp32 AdamW
converges (0.0362 @200). Mechanism: int8 `v` codes round small elements to
zero (block absmax spread), denominator → eps=1e-8, update explodes for
those elements. At eps=1e-4 AdamW8Bit tracks fp32 AdamW (0.0434 @200);
eps=1e-2 undertrains (0.438). Binding constraint: **any int8-`v` engine arm
must ship eps ≥ 1e-4** (or an equivalent denom floor); `galore.py` default
now 1e-4.

### 3.2 Master fidelity — shared-delta sequence (isolates the master)

Protocol: fp32 AdamW8Bit trajectory (256×256, lr 3e-4, 800 steps, fixed
random grads); each arm applies the *same* fp32 deltas. MEASURED:

| master | rel err @100 / @800 | ternary-code agreement @100 / @800 | gate ≥99% |
|---|---|---|---|
| int8 master (ref) | 0.104 / 0.263 | 94.3% / 86.0% | ✗ |
| bf16 master (ref) | 0.022 / 0.061 | 99.4% / 98.4% | ✗ @800 |
| **codes-only ternary (engine)** | 0.579 / 0.631 | **86.1% / 76.7%** | **✗ FAIL** |

The protocol is harsh (random-walk trajectory; many elements sit within one
movement of a ternary threshold, and even the bf16 reference only reaches
98.4% at 800) — but the codes-only arm is far below every reference arm at
both horizons, and rel. err 0.58 is its own quantization floor plus flip
noise. Binding constraint: stochastic flips + block-quantised residue lose
exactly the sub-threshold accumulation that decides crossings. Fix
iteration in §8.

### 3.3 Gradients, scales, bases — probes (MEASURED)

- Grad rel. error (20 iid grads): deterministic round 0.82%, SR 1.16%,
  SR+EF-int8 1.62%. Loss gate for SR-noEF: +0.000002 (§3.1). **Int8
  gradients pass; error feedback dropped** (worse error here, 2.00 B/p).
- Scale storage probe (per-row ternary scales, output rel. err): bf16
  0.199%, e4m3 3.17%. By the owner rule (fp8 unless its error >1e-3; bf16
  ledgered exception with the cost stated): fp8 is 16× worse → **row
  scales are bf16, ledgered** (precision cost 0.2% output scale error,
  accepted deliberately).
- Basis probe (256×32 orthonormal): e4m3 gram deviation 0.0806 vs bf16
  0.0049, but gradient-energy capture vs the fp32 basis: e4m3 1.0010×,
  bf16 1.0001× — capture is unaffected at measurement precision, so the
  **basis stays fp8 bulk** and the gram deviation is the stated cost.
- CPU step timing (768×3168 + 768 params, optimiser only, host under load):
  loop 0.222 s, batched 0.251 s, GaLore 0.265 s (+19% vs loop; first-step
  SVD init excluded). Re-projection SVD: 34.1 s for two matrices on this
  loaded CPU — the cadence cost is first-order on CPU and must be measured
  on GPU; no tok/s claim is made from CPU numbers.

### 3.4 GPU1 — PENDING (never free in window)

Poll (10 min, `nvidia-smi -i 1`): 5,697 MiB held at every sample, util
7–100% — another training process (`.venv/bin/python`). Per instructions:
GPU part stopped, nothing killed. Exact commands when GPU1 is free:

```
cd /home/sehaxe/dormouse2/train
CUDA_VISIBLE_DEVICES=1 DORMOUSE_OFFLOAD_CUDA_TEST=1 uv run --no-sync python -m pytest tests/test_eightbit_offload.py::test_offloaded_state_is_pinned_host_memory_on_cuda -q
CUDA_VISIBLE_DEVICES=1 uv run --no-sync python -m pytest tests/test_eightbit_arms.py tests/test_eightbit_bucket.py -q
# skeleton A/B (191M, configs/train138m.toml, 8192 tok/step = batch1×pack4×seq2048):
# DormouseModel + build_8bit (resident triton) vs build_8bit(offload_states=True)
# vs build_galore(rank=128, reproj_every=50): 5 steps fwd/bwd/opt each,
# torch.cuda.max_memory_allocated() after reset + wall time; loss @200 for the gate.
```

## 4. Accounting — Tier-2 engine (headline), dtype per class

Weighted over the actual 191M skeleton shapes (`configs/train138m.toml`,
191,351,292 params; ternary matrices 186,991,616 = 97.7%). MEASURED
allocations via shape accounting (`/tmp/opencode/bench_rest.py`):

| class | dtype | B/param (weighted) |
|---|---|---|
| ternary codes (packed 2-bit / unpacked int8) | packed / int8 | 0.244 / 0.977 |
| non-ternary master (int8) ×2.3% | int8 | 0.023 |
| ternary residue accumulator | int8 | 0.977 |
| GaLore moments (projected+full fallback) | int8 | 0.305 |
| GaLore basis (18,481,152 elems) | fp8 e4m3 | 0.097 |
| gradients (SR int8, no EF) | int8 | 1.001 |
| bf16 scale ledger (below) | bf16 | 0.003 |
| **Tier-2 total, packed codes** | | **2.65 B/p** (in-memory codes: 3.38) |

**bf16 ledger** (the only bf16-class tensors; elements): per-row ternary
scales 201,324; ternary residue block scales ≈91,305; GaLore moment block
scales ≈28,500 — total ≈321k elements = **0.168% of params** at 191M
(justification: §3.3 scale probe). **fp32 stored elements: 0** — hyperparams
are Python scalars; fp32 exists only in SVD/update registers transiently.
Delta vs the FP8-ceiling draft of this design: basis bf16→fp8 (0.19→0.10
B/p at 768×3168), row scales fp8→bf16 ledger (+0.002 B/p, buys 3.17%→0.20%
output error), EF residual bf16→int8→dropped (grads 3.00→1.00 B/p),
moment scales fp8-with-exponent→bf16 ledger. Delta vs the bf16-sanctioned
draft: basis returns to fp8 bulk; everything else stands.

**Max total params** (activation allowance 2 GiB; static budget = card − 2 GiB):

| stack | B/p | 4 GiB | 8 GiB | 16 GiB |
|---|---|---|---|---|
| current as-configured (ref) | 8.00 | 0.27B | 0.80B | 1.88B |
| Tier-1 factored, momentum (ref, ESTIMATE states 1.05) | 4.05 | 0.53B | 1.59B | 3.71B |
| **Tier-2 engine, packed** | **2.65** | **0.81B** | **2.43B** | **5.67B** |
| Tier-2 engine, codes unpacked | 3.38 | 0.63B | 1.90B | 4.44B |
| Tier-2 packed + offload fallback (§6) | 1.27 GPU | 1.69B | 5.08B | 11.86B |

Extrapolated fits (static + 2 GiB activations, ESTIMATE): 600M Tier-2
packed = 1.59 GB static → fits even a 4 GiB card; 3B = 7.95 GB → fits 16 GiB
(9.95 GB all-in), not 8 GiB; current stack 3B = 24 GB → fits nothing local.
35B-total/3.004B-active (`SPARSE-35B.md`): monolithic Tier-2 packed host
footprint = codes 8.7 GB + residue 33.9 GB + states ≈13.8 GB ≈ 52.5 GiB —
inside the 62.7 GiB host total but above measured free RAM under load;
only the paged active-path form (§7) fits a 16 GiB card. Sensitivity: the
ladder's measured non-static overhead is 1.62 GiB at 8192 tok/step
(checkpointed), so the 2 GiB allowance is roughly consistent; at 2×
overhead the 16 GiB Tier-2 ceiling falls from 5.67B to ≈4.9B.

## 5. Tier-1 arms (external reference only, never in the engine)

`AdamW8BitFactored` (`factored.py`): row/col fp32 second moments for
eligible 2-D matrices (state rule in its docstring: decay-group matrices,
both dims ≥64, ≥16384 elems; token table/norms/small keep per-element v).
Passes the synthetic gate with and without momentum (§3.1) — which is
precisely why it must stay a reference: adopting it inside the engine
would be the dual-stack the owner ruled out. `Int8Master` (`int8master.py`):
1.002 B/p measured, agreement 86.0%@800 (§3.2) — reference arm only.
If the §8 fix iterations fail again, the honest escalation is to re-open
the single-path ruling with these numbers, not to smuggle Tier-1 in.

## 6. Offload fallback (measured on CPU; GPU pending §3.4)

`AdamW8Bit(..., offload_states=True)` (`eightbit.py`): m/v int8 + scales in
pinned CPU tensors; step stages bounded chunks (4M-elem budget: 8 MiB codes,
<~150 MiB fp32 transients) H2D, runs the batched arm's arithmetic verbatim,
D2H back, one device sync per step. `mode="triton"` + offload raises.
MEASURED (CPU tests): fp32 bit-exact vs resident loop and batched arms over
3 steps (rel. err 0.0); bf16 bit-exact vs resident batched given the same
rounding seed; `state_dict` keys/shapes identical, bidirectional
GPU↔CPU-placement load tested on CPU (CUDA placement test exists, opt-in
env-gated, pending GPU1). Tradeoff: persistent saving = 100% of optimizer
state bytes (2.004 B/p → staging only); cost = one H2D+D2H round trip per
chunk per step (~0.8 GB at 191M) + step-end sync. GPU tok/s penalty and
peak-VRAM saving vs resident are **PENDING** (§3.4 commands); the ≤25%
penalty / ≥60% saving gate is neither passed nor failed.

## 7. Expert paging sketch (MoE — design only, not implemented)

For MoE shapes the inactive experts' codes, residue and optimizer states
stay in CPU RAM; per step the trainer gathers only the active experts'
tensors to GPU (pinned H2D), runs fwd/bwd/opt, and returns updated
codes/residue/states. Touchpoints: `model/moe.py` (expert list + router
top-k), `model/block.py` (SwiGLU experts), `train/trainer.py` step
(gather/scatter around the existing step), `optim/galore.py` (per-expert
state dicts already keyed by parameter). Math for `MOE3B.md` primary
(2.876B total, 116.1M active incl. embed): GPU-resident unpacked active
codes+residue+grads ≈ 3×0.116 GB + active GaLore states ≈0.05 GB ≈ 0.4 GB
+ 2 GiB activations — fits any card; host holds packed codes 0.72 GB +
residue 2.81 GB + states ≈1.2 GB ≈ 4.7 GB. For 35B-total/3.004B-active the
host side is 52.5 GiB (above) — paging works only on an idle host, which
is the binding constraint there, not VRAM.

## 8. Blockers and minimal fix iterations (Tier-2 adoption path)

1. **GaLore quality (binding).** +0.237 loss delta @200 at rank32/K50 on a
   full-rank synthetic. Iterations in order: (a) rotate projected moments
   into the new basis on re-projection instead of resetting; (b) basis from
   an EMA of gradients (momentum buffer SVD) instead of the instantaneous
   grad; (c) re-measure at rank 128 on 768-column shapes and on the 191M
   skeleton (GPU commands §3.4) before any adoption claim.
2. **Codes-only flips (binding).** 76.7% agreement @800. Iteration:
   deterministic flip accumulator — carry the accumulated delta in the
   int8 residue and flip exactly on threshold crossing (round-to-nearest),
   reserving stochastic rounding for residue quantisation only; finer
   residue blocks (256); re-measure agreement + closed-loop loss.
3. **eps floor (fixed in code).** GaLore default eps=1e-4; the same floor
   must be a stated invariant for any int8-`v` arm (§3.1).
4. **GPU window (external).** tok/s, peak VRAM, skeleton loss, reprojection
   SVD cost on GPU1, offload A/B — all pending §3.4. CPU step timing
   (§3.3) is not a tok/s proxy and is not presented as one.
5. **Scale growth.** Ternary row scales are fixed at init in the prototype;
   a production master needs a scale-update state (bf16 ledger grows by the
   scale-velocity buffer only if measured necessary).

## 9. Files, tests, checks

New: `optim/galore.py`, `optim/ternarymaster.py`, `optim/gradquant.py`,
`optim/factored.py`, `optim/int8master.py`; `offload_states` in
`optim/eightbit.py` (default off; resident behaviour unchanged).
Tests: `tests/test_factored.py` (factored reference step, state rule,
resume; GaLore basis/rule/resume/bytes), `tests/test_int8master.py`
(master identity/bytes/tracking, ternary codes/packing/saturation, grad
quantiser error + residual price), `tests/test_eightbit_offload.py`
(parity, placement roundtrip, frozen/no-grad skip, builder).
Existing eightbit suites pass on CPU (CUDA-only tests skip with GPUs
hidden). Ruff and mypy clean on all touched files. Benches (session-local,
re-runnable): `/tmp/opencode/bench_regression2.py`, `/tmp/opencode/bench_rest.py`.

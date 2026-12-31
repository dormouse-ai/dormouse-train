# Block rotation before quantization — offline analysis (650M v6)

Date: 2026-12-26. Checkpoint: `/home/sehaxe/dormouse2/train/runs/pretrain_v6_moe_latent/ckpt.pt`
(step 8199, `hi_precision_blocks=1`, `lowbit_mode=nvfp4`, `weight_qat=ternary_native`).
Inputs: one held-out eval-contract window, 512 tokens (`heldout_loss=8.549564`).
Method: CPU run of the real model + hooks; exact nvfp4 per-16 E4M3/E2M1 and absmean ternary
math (`research/rotquant/offline.py`, results `offline_results.json`, weights recheck
`recheck_weights.json`). Rotations are block-diagonal orthogonal along the input dim
(`x -> x M`, `W -> W M`, equivalent to `R x`, `W R^T` in column notation); metrics compare
after inverse rotation in the original coordinates. `rel% = ||x-xhat||/||x||`.

## 1) Activations before nvfp4 per-16 — NO-GO

185 `NativeTernaryLinear` input sites (in dims 64/128/192/1280; routed experts 192/1024).

| site class (dim) | id MSE | id rel% | kurt id | best rot rel% | Had64 rel% | kurt Had64 |
|---|---:|---:|---:|---:|---:|---:|
| attn.proj (1280) | 0.00240 | 8.39 | 28.3 | 8.39 id | 9.05 | 0.21 |
| attn.o_proj (1280) | 0.00275 | 9.27 | 3.60 | 9.27 id | 9.53 | 0.96 |
| attn.gate/q_lat/kv_lat (1280) | 0.00933 | 9.42 | 0.53 | 9.42 id | 9.52 | -0.03 |
| mlp.down_proj/shared (1280) | 0.00900 | 9.46 | 0.28 | 9.46 id | 9.52 | -0.03 |
| mlp.shared.down (128) | 0.0199 | 8.40 | 75.9 | 8.40 id | 9.52 | 1.83 |
| mlp.up_proj (192) | 0.00167 | 9.52 | 3.50 | 9.49 givens2 | 9.51 | 3.46 |
| attn.q_up/kv_up (64) | 0.0084–0.0312 | 9.30–9.47 | 0.5–12.6 | 9.30 givens2/quat4 | 9.36–9.52 | 0.2–3.3 |

Kurtosis collapses on outlier-heavy sites (e.g. `attn.proj` 28.3 -> 0.2, `shared.down`
75.9 -> 1.8), but MSE/rel% is flat or worse: the per-16 E4M3 block scale already adapts
to the block amax, and Hadamard-64 mixes four per-16 scales and is slightly worse.
2D Givens and 4D quaternion are neutral (within ±0.5 pp). No lever here.

## 2) Weights before ternary — offline POSITIVE (gate required)

Per-tensor absmean ternary + RMS-preserving scalar scale (`quant.scale_for_rms`), as in
`quant.ternary_codes` / `quant.py:124-138`. All ternary weights, stacked experts sampled
8 per layer × 3 layers.

| weight class (in dim) | id rel% | Had64 rel% | Had32 rel% | quat4 rel% | givens2 rel% |
|---|---:|---:|---:|---:|---:|
| attn.o_proj (1280) | 84.8 | 64.6 | 64.6 | 76.1 | 80+ |
| attn.v_proj (1280) | 81.3 | 55.4 | 56.0 | 71.1 | — |
| attn.proj (1280) | 70.6 | 60.1 | 60.7 | 69.6 | — |
| attn.kv_lat (1280) | 64.7 | 53.3 | 53.7 | 60.4 | — |
| attn.a_down (1280) | 68.0 | 55.0 | 55.4 | 62.9 | — |
| attn.a_up (64) | 67.5 | 63.0 | 63.0 | — | — |
| mlp.shared.gate (1280) | 77.3 | 61.5 | 62.3 | 72.3 | — |
| mlp.shared.up (1280) | 76.7 | 61.2 | 61.9 | 71.5 | — |
| mlp.shared.down (128) | 69.1 | 50.8 | 51.8 | — | — |
| stacked gate/up (192) | 50.9/51.0 | 49.4/49.5 | 49.4/49.6 | — | — |
| stacked down (1024) | 84.9 | 60.2 | 61.7 | — | — |
| mlp.down_proj (1280) | 48.0 | 47.6 | 47.6 | 47.9 | — |
| mlp.up_proj (192) | 48.8 | 47.5 | 47.5 | — | — |
| mlp.router (1280) | 11.8 | 47.1 | 47.1 | 38.6 | 29.7 |

Unweighted mean over classes: id 62.5%, Had64 55.4%, Had32 55.7%, Quat4 60.7%,
Givens2 61.9%. Large wins on outlier-heavy projections (−15…−33% relative MSE);
near-Gaussian weights flat (−1 pp); the router is already ±0.02 sign codes and rotation
hurts it badly (skip router). Hadamard-64 is the best practical choice.

Caveat: this is a 650M QAT checkpoint where the shadow weights have channel outliers
(kurtosis 10–53). From-scratch screen rotation could behave differently because the
shadow learns in rotated coordinates.

## 3) KDA state (S [B,H=20,64,64], 10 layers) — NO-GO

Kurtosis excess 155 (heavy outliers). Quantisers per-16 on last dim.

| quantiser | id rel% | best rotation rel% | Had64 rel% |
|---|---:|---:|---:|
| fp4 per-16 E4M3 | 10.01 | 10.10 (givens2 both dims) | 10.16+ |
| fp8 e4m3 | 1.80 | 1.86 (givens2 dv) | 2.24 |

Rotation does not reduce error; slight increase.

## 4) GQA KV cache, 3-bit Lloyd-Max — weak positive (low priority)

`k,v [5120,64]` (5 GQA layers, 512 tokens), per-16 RMS scale + Gaussian Lloyd-Max
codebook (computed by Lloyd iteration on N(0,1)). Deferred temporal scale not simulated.

| setting | K rel% | V rel% | attn-output proxy rel% |
|---|---:|---:|---:|
| id (lloyd16) | 17.48 | 19.16 | 23.89 |
| Hadamard16 | 17.47 | 17.43 | 22.87 |
| Hadamard64 | 17.61 | 17.52 | 21.91 |
| Quat4 | 17.56 | 18.07 | 23.77 |
| Givens2 | 17.49 | 18.53 | 23.79 |

V error −9% relative, attention-output proxy −8% relative for Had64; K flat. Modest
compared to per-16 scaling gains; not a 0.02 BPB lever on its own.

## 5) Optimizer m/v (8-bit blocks of 2048 -> 4-bit per-64) — modest positive

Dequantised 8-bit checkpoint m/v for 8 representative matrices, then 4-bit per-64 uniform.

| setting | rel% |
|---|---:|
| id | 10.80 |
| Hadamard64 | 9.16 |
| Hadamard32 | 9.36 |
| Hadamard16 | 9.82 |
| Quat4 | 10.67 |
| Givens2 | 10.69 |

−15% relative error from Had64. Small compared to naive 4-bit damage (+0.236 BPB);
end-to-end gate would be needed and is not obviously enough.

## 6) Gradients (fp8 / fp4) — NO-GO

Representative parameter grads from one backward (256 tokens):

| tensor | fp8 id rel% | fp8 best/rot | fp4 id rel% | fp4 best/rot |
|---|---:|---:|---:|---:|
| attn.q_lat | 2.24 | 2.21 Had64 | 29.2 | 29.2 Had64 |
| attn.gate | 2.23 | 2.21 Had64 | 82.8 | 82.5 Had32 |
| mlp.up_proj | 2.08 | 2.08 id/givens2 | 12.2 | 12.2 id |
| shared.down | 2.20 | 2.19 id | 54.6 | 54.4 Had16 |
| experts.down | 1.32 | 1.77 Givens2 (worse) | 40.3 | 40.3 id |

Rotation is noise-level for fp8 and fp4; below 1 pp.

## 7) Embeddings / head (factored rank 128) — NO-GO

`embed.a [32773,128]`, `embed.b [128,1280]`, nvfp4 per-16 along rank:

| setting | a rel% | b rel% | full a kurt |
|---|---:|---:|---:|
| id | 9.48 | 9.84 | 18.1 |
| Quat4 | 9.47 | 9.86 | 18.7 |
| Givens2 | 9.47 | 9.89 | 17.8 |
| Hadamard64 | 9.51 | 9.85 | 20.2 |

No gain; outliers are rare-token row-norm outliers, not intra-row spikes.

## End-to-end BPB gate — NOT RUN (blocked by GPU lock queue)

The shared GPU lock `/tmp/opencode/gpu_opt.lock` is held by an agent running 12 × 4000-step
`loops_screen` arms (observed: 34+ min elapsed, on arm 1 of 12, ~7.5 min left on that arm);
a 15-min flock wait timed out with the offline job never acquiring the lock. Remaining
subagent wall time did not allow a 4000-step × 2-seed gate (~12 min/run alone, more under
contention). Also, the current `wt-v3/research/latentmoe/runs/e64_l192_sign_retest/run.jsonl`
ends at 4.113 BPB @3999, not the stated healthy 3.581 baseline — confirm source/baseline
before scoring the gate.

Ready launcher (monkeypatch, no model-source edits):
`research/rotquant/rotquant_screen.py` — rotates all ternary weights W M at init, rotates
their activations before nvfp4/ternary (autograd inverse handled by M^T in the rotation
matmul), rotates grouped-expert inputs for `_TernaryGroupedGemm`, skips router by default
(`--rotate-router` to enable), `--kind had64|had32|had16|givens2|quat4`. Suggested runs:

```
flock /tmp/opencode/gpu_opt.lock .venv/bin/python research/rotquant/rotquant_screen.py \
  --config research/latentmoe/e64_l192_sign_retest.toml \
  --out /tmp/opencode/rotquant/runs/had64_s0 --seed 0 --steps 4000 --kind had64
# then seed 1, and a fresh baseline with the same source (2 seeds each)
```

(Pure activation-rotation-only arm is not separable in `lowbit_mode=nvfp4` without
unrotating dequantised activations and making weights dense; offline activation MSE is
flat, so the actionable arm is weight+activation rotation with W'=W M, x'=x M.)

## Compute cost

Hadamard-64 is 6 add/sub stages per 64-element block (or 64 MAC/element as a 64×64
matmul). Applied to every lowbit input: per token ~ sum(6·K) over ~200 linears, <1% of
the active matmul FLOPs at 650M (baseline ~203 ms/step in the ACTSTORE-2B note); expect
≈1–3 ms/step fused, more if separate eager kernels; not benchmarked (GPU lock busy).
A fused Triton WHT kernel would keep overhead in the noise; IsoQuant-style speed gain
(replacing WHT with Givens/quaternion) is not a throughput win here — Hadamard64 has the
best MSE and Givens2/Quat4 are weaker (55.4 vs 61.9/60.7% mean ternary error).

## Verdict

- Activation nvfp4 rotation (1), KDA state (3), gradients (6), embeddings/head (7):
  **NO-GO** (MSE flat or worse despite kurtosis collapse).
- KV 3-bit (4) and optimizer 4-bit (5): modest offline gains (V/attn −8%, m/v −15%
  relative error), worth a cheap gate only after the weight lever.
- Weight ternary rotation (2): **strong offline positive** (mean rel 62.5% -> 55.4%,
  outlier-heavy layers −15…−33% relative MSE) -> **GO for the end-to-end BPB gate**, but
  the gate is **not yet measured** (GPU lock queue); final BPB GO/NO-GO is pending.


---

# Update 2026-12-26: global residual rotation + block 0 int4 vs nvfp4

Script: `research/rotquant/offline_global.py`, results `offline_global.json`.
All matrices from checkpoint step 8199 (block0 int4, blocks1-14 ternary; experts sampled
8/64 per layer). Metric = ||W-Q(W)||/||W|| in rotated coordinates (orthogonal invariant).

## 1) Global residual-stream rotation (QuaRot-style) vs per-matrix vs none

Global M is block-diagonal Hadamard-64 or -128 over `d_model=1280`:
readers of residual get `W M`; writers `M^T W`; readers/writers classification by module
role (`q_lat/kv_lat/a_down/beta/gate/q_proj/k_proj/v_proj/shared.gate/shared.up/down_proj`
readers; `attn.proj/o_proj/shared.down/up_proj` writers; `q_up/kv_up/a_up` + expert
latent matrices internal). Ternary absmean per-tensor.

| subset (matrices) | id rel% (weighted) | per-matrix Had64 | global Had64 | global Had128 | global64 + off-stream per-matrix |
|---|---:|---:|---:|---:|---:|
| all, no router (507) | 79.72 | **70.31** (463/507 improve) | 74.48 (135/507) | 74.41 (135) | 72.98 (459) |
| residual readers (102) | 65.58 | 54.17 (97/102) | 54.17 (97/102) | 53.94 (97/102) | 54.17 |
| residual writers (42) | 74.44 | **58.97** (42/42) | 65.37 (38/42) | 65.25 (38/42) | 65.37 |
| internal attn (q_up/kv_up/a_up, 27) | 104.64 | 102.27 (26/27) | 104.64 (0) | 104.64 (0) | 102.27 |
| internal experts (336 sampled) | 57.54 | 50.43 (298/336) | 57.54 (0) | 57.54 (0) | 50.43 |
| router (14) | 11.93 | 47.41 (0/14) | 47.41 (0/14) | 47.46 (0/14) | 47.41 |

- Pure global residual rotation improves **135/507** matrices (all residual readers/writers
  that it touches), leaves 336 experts + 27 internal-attn untouched, harms router.
- Per-matrix rotation improves **463/507** matrices and beats global on writers: rotating
  the input dim (per-matrix) gives 58.97% vs rotating the output dim (global writer
  requirement) 65.37%. Readers are identical for Had64 (same right multiply on d_model=1280).
- Had128 is within 0.1 pp of Had64 (no gain from larger blocks).
- Exact global residual rotation needs: `embed.b -> b M` (tied head then reads rotated h),
  RMSNorm gains folded into readers (gamma is per-channel diagonal, not rotation-equivariant;
  checkpoint gammas are near 1: final norm mean 1.0016, std 0.0061), and AttnRes query/gate
  parameters transformed (`depth_q/cross_u/final_q -> q M`; `gate_P` input block-diag M;
  at init queries are 0 and gates off, so a from-scratch rotated model preserves the init
  function with gamma=1). During training the learnable gammas/queries adapt in the rotated
  basis; this is not an exact per-channel equivalence after training.
- Conclusion: global residual rotation alone is **worse than per-matrix** because it cannot
  rotate the large internal expert/latent matrices and its writer-side rotation is weaker.

## 2) Block 0: int4_native (E2M1 group-32, bf16 scale) vs nvfp4 (E2M1 per-16, E4M3 scale)

Both formats are 4.5 bits/weight (4 + 16/32 bf16 vs 4 + 8/16 E4M3). Block 0 weights
(`hi_precision_blocks=1`, NativeInt4Linear + int4 stacked experts):

| block 0 subset | int4 id | nvfp4 id | int4 per-matrix64 | nvfp4 per-matrix64 | int4 global64 | nvfp4 global64 |
|---|---:|---:|---:|---:|---:|---:|
| readers | 10.29 | **9.93** | 10.12 | 10.02 | 10.12 | 10.02 |
| writers | 10.39 | **9.06** | 10.20 | 9.84 | 10.45 | 9.23 |
| stacked experts | 10.30 | **9.65** | 10.13 | 9.89 | 10.30 | 9.65 |
| internal attn | 10.21 | **9.62** | 10.33 | 9.63 | 10.21 | 9.62 |
| router | 11.90 | **11.56** | 10.11 | 10.30 | 10.11 | 10.30 |
| **block0 overall** | 10.33 | **9.54** | 10.16 | 9.90 | 10.31 | 9.61 |
| block1+ linears (same 4-bit formats) | 9.90 | **8.88** | 10.19 | 9.66 | 10.13 | 9.24 |

- nvfp4 per-16 E4M3 is more accurate than int4_native on every block0 subset:
  overall 10.33% -> **9.54%** rel (−7.6% rel, −14.7% MSE) at equal nominal 4.5 bits.
  On blocks1-14 linears: 9.90% -> 8.88% (−10.3% rel, −19.5% MSE).
- Rotation does not help either 4-bit weight format (nvfp4 9.54 id -> 9.90 per-matrix,
  9.61 global64; int4 10.33 id -> 10.16 per-matrix best). Weight-scale blocks already
  adapt to block amax; Hadamard mixing gives no additional weight win for these formats.
- Candidate: replace block0 int4_native with nvfp4 per-16 E4M3 weights (same bits, lower
  MSE); also applies to any int4_native block. It is not a same-bitrate replacement for
  ternary blocks 1-14 (2-bit -> 4.5-bit).

## 3) GPU lock / BPB gate

Still blocked at 14:42 UTC: `loops_screen` holds `/tmp/opencode/gpu_opt.lock` for its
12-arm 4000-step sweep (50+ min elapsed, on arm ~3 of 12). No BPB run. `rotquant_screen.py`
now supports `--global-rot` (pure residual reader/writer + embed.b rotation, router kept
unrotated via input inverse-rotation, latent/experts untouched) and rotates block0
NativeInt4Linear in per-matrix mode; untested on GPU due to the lock.

---

# Update 2026-12-27: end-to-end gate rerun + rotation coverage audit

Artifacts: `research/rotquant/runs/{had64_s0,650m_off_1000,650m_eager_1000}/run.jsonl`,
`result.json`, `gpu_job.log`, `snapshot_info.txt`, `snapshot_src_sha256.txt`.
All GPU runs under `flock /tmp/opencode/gpu_opt.lock`, source snapshot taken 14:22 UTC
from the dirty wt-v3 tree (HEAD ed9e76d; concurrent agent edits after that are excluded).

## 1) 191M had64 4000 steps (`bisect_scc0.toml`, seed 0, `DORMOUSE_STEP_CODE_CACHE=0`)

| step | base bisect_scc0 (existing, 2026-12-26 src) | had64_s0 (new snapshot) |
|---:|---:|---:|
| 999 | 4.163090 | 4.257175 |
| 1999 | 3.887812 | 3.813930 |
| 2999 | 3.906547 | 3.665838 |
| 3999 | **3.609843** | **3.546146** |

Direction reproduces (rotation better at 3999) but magnitude is **−0.0637**, not −0.1145
(56% of the lost-log claim); intermediate checkpoints differ in sign at 999 (+0.094,
rotation worse). Caveat: the existing base was produced on the 2026-12-26 source;
the new run used the 14:22 UTC snapshot after concurrent edits to
gradclip/kda/eightbit/model/moe, and the same-snapshot base 1000-step check was dropped
from the GPU batch to fit the lock window. Same-snapshot base 4000 is still required for
an exact delta. Source `had64_s0` did not use `model/rotquant.py`; it used the eager
`_rotate` einsum in `rotquant_screen.py`.

## 2) What is rotated: 191M vs 650M

Inventoried on CPU from both configs with the screen install logic:

| class | 191M (L=12) | 650M (L=15) |
|---|---:|---:|
| NativeTernaryLinear rotated (blocks 1+) | 134 / 145 | 171 / 185 |
| routers skipped (`_rot_skip`) | 11 | 14 |
| `_StackedExperts` ternary rotated (gate/up/down) | 11 | 14 |
| block 0 `NativeNvfp4Linear` NOT rotated | 15 | 15 |
| block 0 stacked `_StackedExperts(kind=nvfp4)` NOT rotated | 1 | 1 |
| embeddings/head (FactoredEmbedding/Head) NOT rotated | both | both |
| AttnResLoop plain params (650M only) NOT rotated | 0 | 6 |

- Block 0 uses `hi_precision_qat="nvfp4"` (`model.py:161-169`, `config.py:68`) and the
  screen only lists `NativeTernaryLinear, NativeInt4Linear` (`rotquant_screen.py:174`),
  so `NativeNvfp4Linear` (`lowbit.py:415`) is never rotated; `_StackedExperts` skips
  `kind != "ternary"` (`rotquant_screen.py:212`). Same both models.
- Per-matrix fold is `W -> W@blockdiag(M)` along last dim and forward is
  `x -> x@blockdiag(M)` (`rotquant_screen.py:91-113,228-235`); scale is recomputed with
  `scale_for_rms` after fold. Router weight/input are both untouched (`:202`), consistent.
- **Inconsistency (both models):** stacked-expert gate/up in `_forward_compact` call
  `_TernarySwiGLU.apply(routed_in, ...)` directly (`moe.py:4899` current; 4887 in snapshot)
  and bypass the patched `_TernaryGroupedGemm`. Only the down projection goes through
  `grouped()` -> `_TernaryGroupedGemm.apply` (`moe.py:4874-4884`) -> `_RotGemm`
  (`rotquant_screen.py:252-259,267`). Thus gate/up weights are folded `W@M` but their
  latent input (192) is NOT rotated -> not the same function as baseline; down is
  consistent. Same latent width 192 and same path in 191M and 650M (`_MOE_COMPACT=1`,
  `moe.py:1863`), so this does not explain the 191M/650M sign difference, but both
  end-to-end numbers (including the 191M win) are contaminated by this basis mismatch.
  A fix must wrap `_TernarySwiGLU.apply` with the same rotation (and `_forward_stacked`
  bmm path if ever used).

## 3) 650M 1000 steps off vs eager (same snapshot, seed 7)

| arm | final BPB (loss) | eval batches | wall s | median ms/step |
|---|---:|---:|---:|---:|
| off | **2.230570** (7.096304) | 16 | 222.2 | 206 |
| eager had64 | **2.240864** (7.129054) | 16 | 295.5 | 367 |

Delta **+0.010294** (eager worse), vs +0.0196 at 200 steps. Still FAIL at 1000 steps
(gap halved); no sign of a rotation win on 650M. Fused WHT was not rerun at 1000.

## 4) Baseline definitions

- 191M base 3.609843 is `research/latentmoe/runs/bisect_scc0/run.jsonl`, generated by
  `/tmp/opencode/bisect_191.sh` with `DORMOUSE_STEP_CODE_CACHE=0` from a sed copy of
  `e64_l192_sign_retest.toml` (identical except `train.out`); the old sign_retest run
  4.1130 was cache=1 and is not the comparator.
- 650M off200 2.658163 matches `main_nvfp4` baseline 2.658163 exactly; both use config
  seed 7, default controller (qb/0.01), 200 steps, 16 eval batches.

## Verdict

NO-GO for RotQuant per-matrix Had64 as implemented: 650M 1000 steps still worse
(+0.0103 BPB) with +78% step time eager; 191M −0.1145 did not reproduce on the current
snapshot (only −0.0637 vs old-code base) and the screen has a real gate/up
W·M vs x·M mismatch shared by both runs. Needs: (a) fix `_TernarySwiGLU` rotation,
(b) rerun 191M base+had64 on one snapshot, (c) rerun 650M fused at 1000/2000.

---

# Update 2026-12-31: consistency fix, paired 191M rerun with 2 seeds, fused 650M, speed

Snapshot: `/tmp/opencode/rotquant_snap2/wt` from dirty `wt-v3` HEAD `ed9e76d` (hashes:
`runs/snapshot_info2.txt`). All GPU runs under `flock /tmp/opencode/gpu_opt.lock`.
Logs: `runs/gpu_job2.log`, `runs/gpu_speed_fix.log`, `runs/summary_fix.json`.

## 1) Consistency fixes

- `research/rotquant/rotquant_screen.py:324` `_RotSwiGLU`, installed at `:352` over
  `moe_mod._TernarySwiGLU`: rotates the latent input `x -> x @ M` before the
  `_TernarySwiGLU.apply` call at `model/moe.py:4899` (`moe.py:4899` in snapshot), matching
  the folded gate/up weights `W@M`. Backward uses the same WHT (`M^T = M`) for `dx`;
  `_TernarySwiGLU.backward` computes shadow grads from the saved rotated `x`, so the shadow
  gradient is in the folded `W@M` basis.
- Second mismatch found and fixed: KDA decay `kda.py:1748-1754` (`_decay_mlp_fp32`)
  reads `self.a_down.weight` / `self.a_up.weight` directly in fp32, bypassing
  `NativeTernaryLinear.forward`; folding those weights rotated W without rotating x. They
  are now skipped (`rotquant_screen.py:259`, `_rot_skip=True`) and stay unrotated in both
  train and decode.
- CPU/dense stacked-expert fallback `_grouped_mm` now rotates the input for tagged folded
  ternary weights (`rotquant_screen.py:331,339`), so rotation is consistent on CPU too.
- Rotation cache (`rotquant_screen.py:140`) scoped to one `Block._branch` or one
  `MoEFFN.forward` call (`:355-356`): linears that share the same input tensor share one
  WHT node forward and backward. Scope clears on exit, so nothing is retained past the
  call into which it was created.

Coverage after the fix:

| model | NativeTernaryLinear | rotated | router skipped | a_down/a_up skipped | stacked ternary rotated | block0 nvfp4 unrotated |
|---|---:|---:|---:|---:|---:|---:|
| 191M | 145 | 120 | 11 | 14 | 11 / 11 | 15 linear + 1 stacked |
| 650M | 185 | 153 | 14 | 18 (9 KDA blocks post-block0) | 14 / 14 | 15 linear + 1 stacked |

### CPU forward/backward parity (`install("had64")` vs unrotated dense-shadow model)

`research/rotquant/parity_cpu.py` (191M config, seq 64, fp32, ternary linear forward and
stacked effective weights read as dense shadows in both arms):

- logits `max_abs_diff = 5.2452e-6`, mean `7.6167e-7`, ref max `7.3366` (`runs/parity_cpu.log`)
- backward check (`parity_cpu_bwd.py`, `runs/parity_cpu_bwd.log`): loss equal, embedding
  grads max diff `5.22e-8`, final-norm grad max diff `1.40e-8`
- installed `_RotSwiGLU` wrapper against a CPU dense autograd twin (`parity_swiglu_cpu.py`,
  `runs/parity_swiglu_cpu.log`): forward `8.58e-6`, dx `2.26e-6`, dWg `1.24e-5`,
  dWu `1.10e-5`
All <= 1e-4 fp32.

## 2) 191M paired run, one snapshot, 4000 steps, 2 seeds, `DORMOUSE_STEP_CODE_CACHE=0`

Config `bisect_scc0.toml`, same snapshot for off and had64; out dirs
`runs/191m_{off,had64}_s{0,1}_4000/`.

| seed | off @3999 | had64 @3999 | delta (had64 - off) |
|---:|---:|---:|---:|
| 0 | 3.629367 | 3.603538 | -0.025829 |
| 1 | 3.589764 | 3.655896 | +0.066132 |
| mean | 3.609566 | 3.629717 | **+0.020151** |

Intermediate evals (BPB @999/1999/2999): s0 off 4.057/4.068/3.805, had64
4.129/3.959/3.763; s1 off 4.164/3.840/4.122, had64 4.167/3.893/4.825. Seed 1 had64 has a
late spike at 2999 and finishes worse. Gate `delta <= -0.02` **FAIL** (mean +0.0202, and
opposite signs across seeds).

## 3) 650M 1000 steps off vs fused had64 (same snapshot, seed 7)

`rotquant_650m_bench.py`, 16 final eval batches, cuda_graph=true.

| arm | final BPB | loss | median ms/step | mean ms/step | wall s |
|---|---:|---:|---:|---:|---:|
| off | **2.200482** | 7.000583 | 211.55 | 213.70 | 224.82 |
| fused had64 | **2.237531** | 7.118448 | 200.15 | 204.91 | 227.80 |

Delta **+0.037049 BPB** (fused worse). Gate `delta <= 0` **FAIL**. The long-run ms/step is
noisy from GPU clock/thermal drift (off ran right after the queued 128k job; fused is
faster on the tail but slower in wall time); the alternating short benchmark below is the
speed reference.

## 4) Speed: fused overhead after cache

Alternating 100-step 650M seed 7 runs (`runs/gpu_speed_fix.log`, 4 JSONs
`runs/650m_speed_*.json`, `--final-eval-batches 1`):

| rep | off median ms/step | fused median ms/step |
|---:|---:|---:|
| 1 | 198.35 | 206.45 |
| 2 | 198.30 | 204.70 |
| mean | 198.3 | 205.6 |

Fused overhead: **+3.6% (+7.3 ms/step)**, down from the earlier +11..14%. Weight folding is
epoch-0 offline (`rotquant_screen.py` rotates W once at init; `model/rotquant.py:123`
only runs the WHT on activations). The cache shares one activation WHT per unique input
within a branch/MoE call (KDA q_lat/kv_lat/gate/beta, GQA q/k/v, MoE shared
gate/up/down_proj, stacked gate/up), and skipping a_down/a_up removed those rotations.
The remaining cost is one WHT per unique input per forward, recompute and backward; to go
lower it must be fused into the lowbit input-quantisation / GEMM epilogue. 191M runs used
the eager einsum rotation and paid +9..10% ms/step (101.3->110.3 s0, 98.2->108.1 s1).

## Verdict

**NO-GO** for RotQuant per-matrix Had64 ternary under the stated gate: 191M mean delta
**+0.0202** (needs <= -0.02; seed deltas -0.0258/+0.0661) at 4000 steps, 2 seeds, and 650M
1000-step delta **+0.0370** (needs <= 0, seed 7). The consistency bugs are fixed and CPU
parity is 5.2e-6 fp32, speed overhead is cut to +3.6%, but neither BPB gate passes.

Caveats: 650M checked at 1000 steps only (range allowed 1000-2000); block0 nvfp4 linears +
stacked nvfp4, embeddings/head, router and KDA a_down/a_up are not rotated; CPU parity uses
dense shadows to isolate basis consistency, not the split quantiser; the source tree was
dirty with concurrent agent edits before the snapshot (hashes frozen in
`runs/snapshot_info2.txt`).

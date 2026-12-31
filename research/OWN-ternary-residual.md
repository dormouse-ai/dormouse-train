# OWN-TECH - Ternary/int4 residual-state computation with error feedback

Date: 2026-12-18. Read-only research; no GPU, code edit, or git. Tags: **MEASURED** (local journal/code/test), **ESTIMATE** (arithmetic from measured inputs), **PAPER** (primary claim not reproduced here), **DESIGN** (unrun proposal). Literature status: websearch returned HTTP 403 on every query, so papers below are cited only from local verified notes (`train/research/RESEARCH50-ternary-native.md`, `VRAM-LEAN.md`, `RESEARCH50-optimizer-memory.md`, `tsct2/01-bitnet-family.md`, `tsct2/04-sub2bit-frontier.md`, `tsct2/05-rotations.md`); none was re-fetched today. No absence claim is proof of novelty.

## 0. Verdict first

**No real FLOP win, no loop affordability, low-probability quality win; at most a narrow memory experiment.** At 650M v3 residual quantization changes zero GEMM FLOPs: actual matmul is 44.9767 TFLOP/step, lowbit projections 40.6407 TFLOP/step (90.4%), and the binding bf16 backward floor is 22.36 TFLOP/step / 90.5 TF = 0.247 s/step [MEASURED/ESTIMATE `SPEED-FLOPS-LEDGER-2026-12-18.md`]. The residual stream is elementwise bandwidth, not 6N.
Exact error feedback needs a full-precision residue; if kept bf16 it is 2.25-2.50 B/elem, *worse* than the 2 B/elem bf16 stream. Only an int8 residue (1.25-1.56 B/elem with scales) saves bytes: 21.9-37.4% of a state copy, at most ~0.65 ms/step optimistic at 8192 tokens (~0.07% of 0.895 s/step) and likely less after extra kernels/reads [ESTIMATE]. Ternary residual error is ~0.76-1.07 sigma RMS under a Gaussian estimate, too coarse; int4 is ~0.11-0.15 sigma RMS and still adds fresh error to the residual bus at 650M, where ternary weights already pay a tax and parity evidence starts at >=1.3B-3B / 100B tokens [PAPER/ESTIMATE]. Error feedback bounds the accumulator, not the per-read perturbation.
An extra loop pass costs +0.851 s/step in Phase 0 (`a2` 1.323 -> `b2` 2.174 s/step, confounded EMA-on/off) [MEASURED]; residual quantization saves <=0.47 ms/pass [ESTIMATE]. It cannot make loops affordable. **Recommendation: CPU verifier only now; optionally one <=4 GPU-h screen if a memory/regularizer result is wanted. Do not fund a full run first.**

## 1. Thesis

Compute the residual stream, and optionally the loop-carried stream and AttnRes block sums, in a compact ternary or int4 state with a stochastic/sigma-delta error-feedback residue carried across sublayers or passes. Plausible benefits: (a) 25-37% less residual-state traffic and checkpoint memory; (b) bounded accumulator drift instead of random-walk quantization bias; (c) maybe low-bit noise regularizes the 650M model. Costs: residual-bus outlier sensitivity, nonlinear amplification through 15-37 layer applications, extra quantize/dequantize kernels, and zero GEMM savings. The thesis is testable, but the arithmetic below kills its FLOP and loop-affordability legs before any GPU run.

## 2. Why this is not the closed lines, and closest literature

| line | what it quantizes | status / number | relation to this proposal |
|---|---|---|---|
| ternary master | optimizer master weight codes | FAIL 98.71% agreement vs >=99% gate [MEASURED brief; `BEST-ARCHITECTURE.md`] | weights, not residual; warns naive SR flip + drifting residue loses tracking |
| int8 master | optimizer master weights | FAIL 86.0% agreement [MEASURED `VRAM-LEAN.md:119-123`] | weights, not residual |
| int8 grads SR + EF | gradient buffer | loss delta +0.000002 PASS, but EF rel err 1.62% vs no-EF 1.16% and 2x bytes [MEASURED `VRAM-LEAN.md:133-137`] | optimizer step; EF passed the loss gate but did not beat no-EF; not evidence EF improves quality |
| int8 EMA + EF | slow EMA copy | Tier-2 adopted stack 8.01 B/p [MEASURED(brief) `BEST-ARCHITECTURE.md`] | optimizer/checkpoint copy, not forward state |
| fp4 dx graph | backward GEMM under CUDA graph | closed by speed: 1.019x vs 1.15x gate; graph refusal stays [MEASURED `FUND-WAVE-SYNTHESIS.md`, `RESEARCH50-fp4dx-graph.md`] | do not reopen; unrelated to elementwise residual state |
| fp4 activation store | one checkpointed input, E2M1 codes | old +21% memory saving, 0 BPB at small scale; identity gradient [MEASURED old small-scale] | no error feedback, no carried state, no loop/compute claim |
| BitNet W1.58A8 / A4 | linear inputs (A8/A4), ternary weights | parity only >=3B/100B; A4 needs Hadamard and costs +0.31-0.41 PPL at 400M-1.3B [PAPER arXiv:2402.17764, 2504.18415; local tsct2] | residual stays bf16; closest activation-quantization tax evidence |
| ParetoQ QAT | 1-4 bit weights, 125M-3B | 90% FP + 10% QAT beats scratch; ~30B tokens for <=2 bit [PAPER arXiv:2502.02631] | low-bit training needs budget; 32.8M tokens is far below anchor |
| QuaRot / SpinQuant | PTQ W4A4KV4, residual rotation | residual rotation removes outliers; 7B+ evidence; prerequisite for residual quantization [PAPER arXiv:2404.00456, 2405.16406; local tsct2/05] | supports risk and a folded-rotation arm; no temporal EF |
| TernGrad / ECO / LDAdam | SR gradient ternarization / master-free FP8 EF / generalized optimizer EF | TernGrad unbiased, communication-bound [PAPER 1705.07878]; ECO feeds error into momentum [PAPER 2601.22101]; LDAdam EF rejected on bytes [local] | closest EF mechanisms are optimizer/gradient-side, not residual-stream-side |
| FP4 all-GEMM training | all Linear GEMMs FP4 with SR gradients/activations | simulated [PAPER 2505.19115, local FUND note] | validates low-bit linears, not the residual bus |

**Literature gap, honestly stated:** no verified primary was found for temporal error-feedback quantization of the residual stream or loop state inside a transformer. That is a DESIGN opening, but the nearest evidence says low-bit activations are sensitive to outliers and need rotation/scale design (QuaRot/SpinQuant), while EF's benefit is already ambiguous on gradients in this repo. Websearch failure means "no primary located", not "no prior exists" [PAPER/uncertainty].

## 3. Arithmetic: bytes, FLOPs, error-feedback bounds, quality risk

### 3.1 Unit and byte ledger

One residual copy at T=8192, d=1280 is N = 10,485,760 elements; bf16 = 20.9715 MB (20.0 MiB). Per-token bf16 scale costs 16,384 B (0.00156 B/elem); group-32 bf16 scale costs 655,360 B (0.0625 B/elem). Codes are packed 2-bit (ternary) or 4-bit (int4); residue is 8-bit in units tied to the group scale (no extra scale).

| stream state | B/elem | MB per copy | saving vs bf16 |
|---|---:|---:|---:|
| bf16 baseline | 2.0000 | 20.97 | 0% |
| ternary, no EF (per-token scale) | 0.2516 | 2.64 | 87.4% |
| int4, no EF (per-token scale) | 0.5016 | 5.26 | 74.9% |
| ternary + bf16 residue (exact accumulator) | 2.2516 | 23.61 | **-12.6% (worse)** |
| int4 + bf16 residue (exact accumulator) | 2.5016 | 26.23 | **-25.1% (worse)** |
| ternary + int8 residue, per-token scale | 1.2516 | 13.12 | 37.4% |
| int4 + int8 residue, per-token scale | 1.5016 | 15.75 | 24.9% |
| ternary + int8 residue, group-32 scales | 1.3125 | 13.76 | 34.4% |
| int4 + int8 residue, group-32 scales | 1.5625 | 16.38 | 21.9% |

[ESTIMATE from element counts; exact bytes must later be measured from packed buffers.] The exact-accumulator trap is real: storing a bf16 residue erases the byte win. An int8 residue grid of 255 steps over [-S/2, S/2] makes the state cheaper but adds residue requantization error (bound below). At long context, 131,072 tokens is 16x the copy: one compact int4+int8 copy saves 0.126 GB; 15 saved stream copies save at most ~1.88 GB [ESTIMATE scaling]. AttnRes keeps several live block sums (`v0..v4`), so at 8192 tokens actual peak saving is plausibly ~0.10-0.25 GiB, not 0.5 GiB [ESTIMATE]. KDA state is only 192 KiB/layer [`CHEAPEST-FLOPS-PROGRAM.md:136`], so quantizing KDA/loop carry itself is negligible in bytes.

### 3.2 FLOPs and wall time

- **GEMM FLOPs saved: exactly 0.** Weights, linears, shapes, checkpoint recompute, and attention/KDA math are unchanged. Actual matmul 44.9767 TFLOP/step, lowbit linears 40.6407 TFLOP/step, bf16 backward floor 0.247 s/step [MEASURED/ESTIMATE ledger]. Elementwise quantize/error-add is O(N) per site, ~3-30 GFLOP/step (<0.1% of matmul), so a FLOP claim is impossible without changing the GEMMs themselves.
- **Bandwidth best case:** if every residual read+write were fused and every state access used the compact copy, each state touch saves `2*(2 - 1.2516) = 1.497 B/elem` = 15.70 MB/touch at 8192 tokens. There are 30 sublayer writes per token at P1 (2 per block x 15), so the absolute ceiling is 30 x 15.70 MB = 471 MB/step = 0.646 ms/step at 729 GB/s, or 0.07% of 0.895 s/step [ESTIMATE]. Extra norm/reader reads and quantize/dequantize kernels are not free; net could be negative.
- **Loops:** Phase 0 actual P2/P3 used 26/37 layer applications/token (11 extra per pass; PHASE0-VERDICT table) and measured +0.851 s/step for P2 vs P1 [MEASURED, EMA confound]. An extra pass has 22 sublayer writes; even at the bandwidth ceiling that saves 345 MB / 729 GB/s = 0.47 ms/pass, ~0.06% of the pass cost [ESTIMATE]. Residual quantization may at best reduce graph-OOM activation memory, not make loop compute affordable.
- **Long context:** residual state is O(T*d) and bandwidth saving scales linearly, but GQA attention is O(S^2) and KDA is recurrent; residual compactness does not cut those FLOPs. It is a memory-capacity tool only.

### 3.3 Formal error-feedback bounds (and what they do not bound)

Let `Q_t` be a nearest quantizer on a grid of step `D_t` (ternary levels `-S,0,S`, `D_t=S=amax`; int4 levels `-7S..7S`, `D_t=S=amax/7`), with no saturation because the group scale is derived from `amax`. Let `q_t` be the stored code, `e_t` the true residue, and `r_t` the stored residue. For each state write `w_t`:

```
v_t   = D(q_{t-1}) + R(r_{t-1}) + w_t
q_t   = Q_t(v_t)                       # packed low-bit state
e_t   = v_t - D(q_t)                   # true residue
r_t   = quantize_residue(e_t)          # exact: r_t=e_t; compressed: int8 grid
```

1. **Exact telescoping (exact residue).** If `r_t=e_t` and arithmetic is exact, then `D(q_t)+e_t = v_t = D(q_{t-1})+e_{t-1}+w_t`, so inductively `D(q_t)+e_t = x_0 + sum_{i<=t} w_i` exactly. Accumulated quantization drift is zero; the effective state tracks the requested sum to machine precision.
2. **Local bound (deterministic nearest).** For every coordinate, if no saturation, `|e_t,i| <= D_t/2`. For int4 with group `amax`, that is `<= amax/14` per element. For ternary, `D_t=amax`, so the bound is `<= amax/2`: valid, practically coarse. With stochastic two-point rounding, `E[q_t|v_t]=v_t`, `|e_t,i| <= D_t`, and per-coordinate variance `<= D_t^2/4` [DESIGN/standard quantizer property].
3. **Compressed int8 residue.** With 256 int8 levels (255 steps) over `[-D_t/2, D_t/2]`, residue rounding error satisfies `|rho_t| <= D_t/510`. The recurrence gives `D(q_t)+r_t = x_0 + sum w_i + sum rho_i`; worst-case tracking error over `T` state writes is `<= T * D_t/510` (P1 T=30: 0.059 D_t; P2 T=52: 0.102 D_t; P3 T=74: 0.145 D_t; stochastic unbiased residue gives RMS `~sqrt(T) D_t/883` if `rho` is zero-mean [ESTIMATE/DESIGN]). Exact bf16 residue avoids this but has no byte win.
4. **The bound that matters, nonlinear propagation.** The block reads `D(q_{t-1})`, not the effective state `D(q)+e`. If the full recurrence is `z_t = z_{t-1}+f_t(z_{t-1})` and blocks are `L_t`-Lipschitz, the read perturbation obeys `||eta_t|| <= (1+L_t)||eta_{t-1}|| + L_t ||delta_{t-1}||`, with `||delta_{t-1}|| <= D_t/2` for nearest rounding. No depth-uniform guarantee exists unless block maps are contractive; residual blocks generally are not. Error feedback bounds the accumulator, **not** output quality, and cannot remove the per-layer perturbation seen by norms/readers.

### 3.4 Quality risk

For Gaussian inputs with `amax/RMS ~3.7` per token (`~2.6` per group-32), uniform quantization variance `D^2/12` gives: ternary per-token error std `~1.07 sigma` (SQNR ~-0.6 dB), ternary group-32 `~0.76 sigma` (+2.4 dB); int4 per-token `~0.153 sigma` (+16.3 dB), int4 group-32 `~0.108 sigma` (+19.3 dB) [ESTIMATE; real heavy tails make amax/RMS worse]. QuaRot/SpinQuant exist precisely because residual outliers break per-token scales [PAPER]. This is fresh noise injected up to 30-74 times/token on top of already ternary weights + NVFP4 linear activations. No measured evidence says this regularizes; at 32.8M tokens and 0.05 tok/param the model is undertrained, and low-bit weight taxes at <1.3B are documented [PAPER/MEASURED]. A quality win would be a surprise, not a plan.

## 4. New mechanism, formal invariants, external verifier

**ERRES (Error-feedback Residual State), DESIGN.** Keep all shipped arithmetic: `ternary_native` weights, block-0 int4, NVFP4 linears, bf16 shadow, AdamW8bit, EMA, optimizer unchanged. Replace only the carried residual stream (and optionally AttnRes block sums / loop message state; seam `model/block.py:341-359`, `model/loops.py:398`, `model/model.py:515-591`) with packed `E3` (2-bit) or `E4` (4-bit) codes + per-group bf16 scale + int8 sigma-delta residue tied to the same scale. Use a fixed folded orthogonal/Hadamard transform on the residual bus (embedding + every residual reader/writer, as in residual-rotation literature) as a required arm, because per-token amax scales on raw outliers are otherwise meaningless [DESIGN; PAPER precedent QuaRot/SpinQuant]. Fuse quantize/error update into the residual-add epilogue so no extra full-state traffic is created; do not quantize linear weights or optimizer state here.

**Formal invariants to enforce (all DESIGN, CPU-checkable):**
- I1 exact mode: `D(q_t)+e_t` equals fp64 reference accumulated stream to `<1e-5` relative scale; int8 mode: per-coordinate tracking error `<= T*D/510` and no saturation.
- I2 local error: measured `max |e_t|/D_t <= 0.5` (exact) and `<= 0.5 + 1/510` (int8 residue); saturation count exactly 0; group scales finite; all-zero groups use eps.
- I3 stochastic residue: conditional mean error within 3 standard errors over >=1e6 trials, variance `<= delta^2/12` per coordinate; deterministic replay for fixed key.
- I4 liveness/counters: `res_state_writes` equals 30*steps at P1 (52/74 for P2/P3 if loop tested), `res_ef_applies` >0 every step, `res_residue_rounds` >0, `res_sat_frac=0`; any zero counter or missing value voids the run. No silent fallback to bf16.
- I5 accounting: packed state bytes measured from actual buffers match the table within 0.1%; peak memory and CUDA-event step time reported separately from FLOP arithmetic.
- I6 graph safety: keyed/counter-based RNG only, no host sync; >=1000 clean graph replays if graph is claimed; else report eager explicitly.

**External verifier (independent, not a golden hash of our run):** a separate NumPy/fp64 script in the experiment workspace, written without importing the engine quantizer, implements the recurrence above and checks I1-I3 on fixed synthetic Gaussian/outlier vectors and dumped real-model stream samples (fixed batch); it compares engine packed state/decoded values against its own fp64 trajectory with tolerances predeclared. A second external check reads state-dict shapes/itemsizes and computes bytes from first principles; a third checks eval uses the fixed manifest with autocast off. Pass/fail is recorded before any quality number is read.

## 5. Decisive cheap experiment

Rates: Phase 0 measured 0.861 s/step plain, 1.323 s/step AttnRes P1 at 8192 tok/step [MEASURED; single seed, eval SE ~0.072 BPB at 16 windows]. Use identical seed/data order, eval windows, manifest, and fresh paired baseline arms; eval autocast off, batches>=16. Any 0.02 BPB claim needs paired same-window deltas and 2 seeds; a 1000-step screen is kill-only, not a quality claim.

**E0 CPU-only (<=1 CPU-h, gate before GPU).**
1. Implement the external fp64 verifier and byte checker; run I1-I6 on synthetic and saved stream sample. Kill the mechanism if any formal bound or byte identity fails.
2. Measure `RMS(q-v)/RMS(v)` and `amax/RMS` on fixed real stream samples (or heavy-tailed surrogate): kill E3 before GPU if per-token RMS relative error >0.30; kill E4 if >0.20; drop an unrotated arm if saturation/outlier blowup occurs. This CPU gate likely kills ternary residual immediately and may kill int4 too.

**E1 GPU screen (<=4 GPU-h, 2 seeds, 1000 steps, 8192 tok/step).**
Arms: `A0` bf16 plain P1; `B0` bf16 AttnRes P1; `C4` E4+int8 EF stacked on AttnRes P1; `D4` same as C4 but **no EF** (isolates EF from plain quantization); `E3` only if E0 passes. That is 4-5 arms x 2 seeds at 0.24-0.37 h/1000 steps = 2.7-3.4 GPU-h plus eval overhead, within 4 GPU-h. Include CUDA-event step time, peak GiB, counters, and per-layer stream-perturbation audit.

Pre-registered screen gate: proceed to E2 only if (a) 2-seed mean paired `dBPB(C4-B0) <= +0.03` and no seed diverges/NaNs, (b) EF is not dominated by no-EF: `dBPB(C4-D4) <= -0.01` or C4 uniquely buys the memory/speed win, and (c) wall is within +3% of B0 with peak saving >=0.25 GiB or wall faster than B0. **Kill C4 immediately if `dBPB(C4-B0) > +0.04` at the screen, saturation/counters/verifier fail, or wall regresses >3% with peak saving <0.25 GiB.** Kill the EF claim if D4 >= C4 - 0.01. Compare against plain A0 too: if C4 is > +0.02 worse than A0, no efficiency/quality story remains.

**E2 full confirm (<=15 GPU-h, only after E1 pass).** 4000 steps, 2 seeds, paired same-window: `A0` plain, `B0` AttnRes P1, `C4` E4+EF+AttnRes, `D4` E4 no-EF control, and optionally `E4_plain` E4+EF on plain P1 to test regularizer separate from AttnRes. Measured rates give ~9-12 GPU-h plus eval/checkpoint under the 15 GPU-h cap.

Pre-registered E2 gates:
- **Quality win (regularizer or new best):** `dBPB(C4-B0) <= -0.02` on both seeds (paired 95% CI excludes 0), and `dBPB(C4-A0) <= -0.02`. A tie with plain A0 is not a quality win because AttnRes P1 is the stronger measured baseline (3.4683 vs 3.8689 BPB at 4000 steps, single seed) [MEASURED].
- **Memory-only adoption:** `dBPB(C4-B0) <= +0.005`, peak saving >=0.50 GiB, wall >=0.98x B0; no FLOP claim is permitted (GEMM FLOPs are unchanged). If peak saving is <0.25 GiB at 8192 tokens, reject as not worth kernel complexity; only a long-context capacity pilot (32k-131k tokens) could revisit it.
- **Efficiency/FLOP win:** impossible by arithmetic; reject any claim of >=10% FLOP cut. Wall speedup claim requires >=1.05x vs B0 at equal BPB; pure residual bandwidth cannot reach it without uncheckpointing, which must be measured as a separate confound.
- **Kill E2:** `dBPB(C4-B0) > +0.02` (2-seed mean) or any seed diverges; no-EF D4 is equal/better than C4 by >0.01 BPB (EF not load-bearing); wall regression >5%; peak saving <0.25 GiB; counter/verifier/byte check failure; graph replay failure.
- **Loop affordability:** close now without GPU. Even zero-cost residual state cannot offset +0.851 s/pass. Only if quality `C4-B0 <= -0.02` passes may one P2 arm be added later; its pre-registered gate would be `<= -0.02` BPB vs B0 at <=1.10x B0 wall, which the arithmetic says is unreachable.

## 6. Publishable claim and ablations

**Claim ceiling if E2 passes (likely negative result otherwise):** "At 650M, a 4-bit residual stream with compressed sigma-delta error feedback [preserves/improves] held-out BPB by X vs the bf16 AttnRes P1 baseline, with Y GiB peak activation saving and no GEMM FLOP reduction; error feedback, not quantization alone, accounts for Z." If it fails, the publishable result is a clean negative with a formal bound: "Exact EF gives a bounded accumulator but zero GEMM FLOPs and net-negative bytes with a bf16 residue; compressed int8 EF saves at most 25-37% of residual traffic (<0.1% step time) and does not make loops affordable or improve BPB at 650M." That is useful negative evidence for the loop/precision program.

Ablations needed for any positive claim: (1) E3 vs E4 vs bf16; (2) EF on vs off (`C4` vs `D4`); (3) exact bf16 residue vs compressed int8 residue (bound vs bytes); (4) residual rotation on/off (folded Hadamard; isolate outlier failure); (5) scale granularity per-token vs group-32; (6) residual bus only vs residual + loop carry; (7) 2 seeds and paired same-window eval; (8) if memory-only, token-length scaling (8k vs 32k/131k) with attention/KV memory reported separately. Do not bundle with weight-QAT, optimizer, or loop changes; one mechanism at a time.

## 7. Honest verdict

**Close the FLOP and loop-affordability thesis. Keep only an optional CPU-gated memory/regularizer screen.** Formal EF is mathematically clean for accumulation and worth documenting, but its read-side perturbation is not bounded at depth, ternary residual is too coarse (est. >0.7 sigma RMS), int4 is marginal (~0.11-0.15 sigma RMS), and the byte win requires an int8 residue whose saving is ~0.1% of step time. Existing measured facts already point hard negatives: ternary/int8 masters failed tracking gates; int8 grad EF passed the loss gate but did not beat no-EF; int8 EMA is an optimizer-side success; fp4 dx graph is closed by speed; loops fail quality and cost ~0.85 s/pass. Probability of a quality win beating AttnRes P1 at 4000 steps is low (<10%, judgment); probability of a meaningful wall/FLOP win is ~0. If manager wants a single cheap falsification, spend <=1 CPU-h on the verifier and at most 4 GPU-h on E1, with E2 blocked unless the pre-registered screen passes. No GPU time now.

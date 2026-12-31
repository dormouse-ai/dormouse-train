# RESEARCH50 — Chinchilla-optimal under ternary + FP4, re-derived

**Date:** 2026-12-13. Docs/arithmetic only. No training, no downloads beyond paper reads.
**Question:** when bits/param differ (FP16 vs ternary 1.58 vs FP4), where is the
compute-optimal (N, D) point, and does ternary move it toward more params / fewer tokens?
**Inputs:** our ladder (`train/research/SCALING-LADDER.md`: 191M anchor, median
25,343.9 tok/s, export 2.1667 bits/param blend, Hoffmann Approach-3 constants).

## 1. Primaries (verified this session)

| source | id | what is taken |
|---|---|---|
| Hoffmann et al., Chinchilla | arXiv:2203.15556 | L(N,D)=E+A·N^−α+B·D^−β, Approach 3: α=0.34, β=0.28, A=406.4, B=410.7, E=1.69 (nats); N_opt(C)=G(C/6)^a, D_opt(C)=G^−1(C/6)^b, G=(αA/βB)^{1/(α+β)}, a=β/(α+β)=0.4516, b=α/(α+β)=0.5484. ~20 tok/param at our scales. |
| Muennighoff et al., Data-Constrained | arXiv:2305.16264 (NeurIPS 2023) | Effective tokens D′ = U_D + U_D·R*_D·(1−e^{−R_D/R*_D}), R_D = epochs−1 (their Eq. 5); symmetric effective-params N′. Findings: ≤4 epochs ≈ fresh data; returns decay after; ~40 epochs worthless. Under a data cap the compute optimum shifts to **smaller N, more epochs** (their Fig. 1). Fitted R*_D/R*_N numeric values were not retrieved from the PDF this session — see §5 consistency check, labeled ESTIMATE. |
| Ma et al., BitNet b1.58 | arXiv:2402.17764 | Ternary {−1,0,1}, log2(3)=1.585 bits info. Claims FP16 parity only **from 3B params at 100B tokens** (vendor, one lab). 700M: behind FP16 (12.87 vs 12.33 PPL; Δ = ln(12.87/12.33) = 0.043 nats). 3B: 9.97 vs 9.61 PPL vs FP16 (Δ≈0.037 nats). No scaling exponent fitted. |
| Liu et al., ParetoQ | arXiv:2502.02631 (NeurIPS 2025) | Unified 1/1.58/2/3/4-bit QAT, 125M–3B. Sharp transition between 2 and 3 bits. At equal **effective size** (bytes), ternary ≈ 2-bit ≈ 3-bit, all beat 4-bit. 600M ParetoQ ternary beats prior 3B ternary SoTA. QAT saturates ~30B tokens at 1.58-bit. |
| In-house ladder doc | SCALING-LADDER.md §5 | Ternary quantization tax at <600M cited +0.23–0.33 nats even at 100–300B tokens (`research/BEST-DATA.md` §2 ← `research/TERNARY-COST.md`); parity only ≥1.3B/100B. Our export blend = (11×2+1×4)/12 = 2.1667 bits/param. |

Conflict flagged up front: vendor PPL gaps at 700M/3B imply Δ≈0.04 nats, while the
in-house/BEST-DATA tax at <600M is 0.23–0.33 nats. Both cannot describe the same
recipe; the spread is carried through as ranges below, not averaged away.

## 2. Model: effective params (ESTIMATE framework, not a fitted law)

Ternary (and FP4) QAT keeps FP16 latent weights in training, so training FLOPs stay
≈6ND regardless of stored bits. What changes is capacity per param. Model:

```
N_eff = η(b, N, D) · N        L_tern(N,D) = E + A·N_eff^−α + B·D^−β
η = [1 + Δ / (A·N^−α)]^(−1/α)   from A·[(ηN)^−α − N^−α] = Δ (tax in nats)
```

η is **ESTIMATE**, derived per rung from a tax anchor Δ, not measured:
A·N^−α = 0.621 nats @191M, 0.421 @600M, 0.244 @3B (α=0.34).

| rung | Δ anchor (nats) | η | source |
|---|---:|---:|---|
| 191M ternary | 0.28 (0.23–0.33) | **0.34** (0.29–0.40) | in-house TERNARY-COST via ladder §5 |
| 600M ternary | 0.09 (0.04–0.20) | **0.57** (0.32–0.77) | ESTIMATE: vendor 700M Δ=0.043 low end; in-house tax high end; ParetoQ 600M strength mid |
| 3B ternary | 0.037 (0.04–0.08) | **0.66** (0.43–0.66) **ESTIMATE** | b1.58 3B PPL gap. Note: small Δ at large N still maps to η<1 because A·N^−α is small — η-model sensitivity, see §6 |
| FP4 (600M) | 0.015 (0.01–0.03) | **0.90** (0.87–0.93) **ESTIMATE** | ≥3-bit regime stays near pretrained distribution (ParetoQ); weight-only FP4 near-lossless |
| FP4 (191M) | 0.03 | **0.87 ESTIMATE** | same, small-model penalty |

## 3. Re-derivation at fixed compute C (the allocation shift)

Substitute N_eff = ηN into Hoffmann's optimum. Effective compute is ηC/6, so
N_eff* ∝ (ηC)^a, D* ∝ (ηC)^b, and actual params N* = N_eff*/η:

```
N*_tern / N*_FP = η^−b = η^−0.5484      D*_tern / D*_FP = η^b = η^0.5484
(D/N)*_tern = (D/N)*_FP · η^{2b} ≈ 20 · η^{1.097}   (≈20η within 7% for η∈[0.3,1])
```

Baseline ladder points (D=20N): 191M→3.83B tok, C=4.38e18; 600M→12.0B, C=4.32e19;
3B→60.0B, C=1.08e21 FLOP.

### Ternary-corrected optima at the same compute (ESTIMATE, mid-η)

| rung (C held) | FP point | η mid | ternary N* | ternary D* | D*/N* | export @2.1667 bp (vs FP16 MB) |
|---|---|---|---:|---:|---:|---|
| 191M rung | 191M / 3.83B | 0.34 | **348M** (×1.82) | **2.10B** (×0.55) | 6.0 | 94 MB (vs 382 MB) |
| 600M rung | 600M / 12.0B | 0.57 | **820M** (×1.37) | **8.78B** (×0.73) | 10.7 | 222 MB (vs 1,200 MB) |
| 3B rung | 3.0B / 60.0B | 0.66 | **3.77B** (×1.26) | **47.8B** (×0.80) | 12.7 | 1,021 MB (vs 6,000 MB) |

Ranges: 191M N*×1.66–1.99 / D*×0.50–0.60; 600M N*×1.16–1.87 / D*×0.53–0.86
(wide — Δ anchors conflict, §1); 3B N*×1.26–1.58 / D*×0.63–0.80.
Wall-clock at same C is unchanged (hours = C/rate); tok/s falls ∝1/N*.

### FP4-corrected optima (ESTIMATE)

η≈0.87–0.90 → N*×1.06–1.08, D*×0.93–0.95, D*/N*≈17–18. **FP4 barely moves the
Chinchilla point** (+6% params, −5% tokens at 600M); its win is 4× smaller export,
not reallocation.

## 4. Memory-constrained frontier (bits fixed instead of FLOPs)

Fix deployed bits M = b·N. Effective params per deployed bit = η/b:

| format | b (bits/param) | η ESTIMATE | η/b | vs FP16 |
|---|---:|---:|---:|---:|
| FP16 | 16 | 1.00 | 0.0625 | 1.0× |
| ternary, info | 1.585 | 0.34–0.66 | 0.21–0.42 | 3.4–6.7× |
| ternary, our export blend | 2.1667 | 0.34–0.66 | 0.16–0.30 | 2.5–4.9× |
| FP4 | 4 | 0.87–0.90 | 0.22 | 3.5× |

Same bytes as FP16 191M (382.7 MB): ternary buys 1.41B params → N_eff 0.40–0.56B
(2.1–2.9× the FP16 191M); FP4 buys 765M params → N_eff ≈0.67B (3.5×).
Consistent with ParetoQ: per deployed bit, 1.58–3-bit tie at the top and beat 4-bit
because η falls slower than b in that range... except our η_191 (0.34) makes FP4
win per-bit at small N. Per-bit ranking is η-estimate-sensitive — treat as ESTIMATE.

## 5. Data-constrained interaction (Muennighoff)

Ternary *lowers* D* (×0.55–0.80), so the unique-data requirement at the optimum
falls 20–45% — data pressure eases relative to FP Chinchilla. Where a pool is
capped (our chat ~0.5B, agent effective-unique; web/code streamable ≫ need,
ladder §6), Muennighoff Eq. 5 applies: D′ = U + U·R*_D·(1−e^{−R_D/R*_D}).
Consistency check with R*_D=15 (**ESTIMATE**, fitted value not retrieved):
D′/U = 1.97 @2 epochs, 3.72 @4, 6.59 @8, 10.48 @16, 14.9 @40 — matches their
qualitative findings (≤4 epochs ≈free, rapid decay after, ~worthless by 40).
Their allocation result (data cap → smaller N, more epochs) pushes **opposite** to
the ternary shift (+N, −D). Net for our ladder: web/code uncapped → ternary shift
stands; chat/agent slices capped → reallocate to web per ladder §6, never backfill
epochs beyond 4 on those slices.

## 6. Decisive check: does ternary shift the optimum to more params, fewer tokens?

**Yes — under fixed compute, in every anchor range, by construction of the model
and by the sign of every measured tax.** A ternary param carries η<1 effective
params, so at fixed 6ND the loss-minimizing bundle holds more, weaker params and
fewer tokens: N*×η^−0.548, D*×η^0.548, tokens/param 20→6.0 (191M rung),
10.7 (600M), 12.7 (3B) mid-ESTIMATE. FP4: same direction, ≤8% magnitude.
Caveats, load-bearing: (1) η is derived from Δ anchors via the η-model, not
measured — if the true tax is additive-in-nats and N-independent, the shift is
smaller and driven by dΔ/dN only; direction survives, magnitude does not.
(2) η almost certainly rises with D (BitNet parity needs 100B tokens); at D*≈48B
the 3B-rung η may be understated. (3) Training VRAM still binds: ternary N*=820M
at the 600M rung fits (8 B/param as-configured ≈6.6 GB + 1.62 overhead < 14.9 GiB),
but 3.77B at the 3B rung does not (ceiling ≈1.78B, ladder §3) — that rung needs
optimizer/EMA changes regardless.

## 7. Spec sheet (for the plan)

- Ladder FP points unchanged: 191M/3.83B, 600M/12.0B, 3B/60B tokens.
- If ternary-export is the product: budget **348M @2.1B tok** (191M-compute rung),
  **820M @8.8B tok** (600M rung) — ESTIMATE, ranges §3. Expect D*/N* ≈6–13, not 20.
- If FP4-export: keep Chinchilla points (±8%); spend the saving on export size only.
- Never train ternary below ~350M params expecting parity (η≈0.34 ESTIMATE);
  smallest defensible ternary rung is the 600M-compute point (820M params).
- Data: ternary D* cuts unique-token need 27% at 600M rung (12.0B→8.8B); cap
  chat/agent slices, ≤4 epochs on capped pools, rest to web.
- Rejected: bits-proportional allocation D*∝20·(b/16)·N (tok/param 2.0) — no
  primary supports linear-in-bits capacity; η-model above supersedes it.

## 8. Provenance / reproducibility

- Constants: Hoffmann Approach 3 (α=0.34, β=0.28, A=406.4, B=410.7, E=1.69);
  a=0.4516, b=0.5484. Ladder anchors from `train/research/SCALING-LADDER.md` §1–2.
- Arithmetic recomputed this session (python3): A·N^−α values, η(Δ) inversions,
  η^±0.5484 shifts, C=6ND checks (product invariant verified), export MB.
- Papers read via PDF: arXiv:2203.15556, 2305.16264 (Eq. 5 + abstract findings;
  fitted R* values not retrieved), 2402.17764, 2502.02631.
- Everything derived from a Δ anchor is labeled ESTIMATE. No fitted ternary
  scaling law exists in the primaries (BitNet claim is qualitative; ParetoQ
  fits no exponent) — a fit from our two same-N points would be invented
  (ladder §5), so none is attempted.

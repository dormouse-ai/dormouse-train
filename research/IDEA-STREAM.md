# IDEA STREAM — continuous mechanism ideas (EXPONENT HUNT)

Rule: stream never stops. After every verdict, add the next batch. Each idea: one-line mechanism,
why it could be >= x10, cheapest gate (<= 2 GPU-h or CPU-only), kill criterion.
Closed lines (do not re-propose without a NEW mechanism): JEPA text, loops-for-BPB, tape arena,
CODI latent CoT, LSA/MSA2/SGF, GaLore/ternary master, TTT general, hypernets capacity, GQA
sharpness, MoBA, MTP low acceptance, infinite loops, block-diffusion (naive), Binder VSA (plain).

## Batch 2026-12-21 (manager)

1. Induction-bias head (exact-match prior in attention). Add an architectural bias: query at t
   attends with a bonus to keys j where x_{j-1} == x_t (the token after the last occurrence of
   the current token). This hard-wires the induction circuit (copying, in-context names).
   Why: our KDA recall is weak (cross-seam 0/40); copying is the core of LM.
   Gate (CPU/1 GPU-h): 20-40M, BPB vs baseline + copy task. Kill if BPB not better.

2. Continuous cache (context pointer mixture). Mix the model distribution with a copy
   distribution over the current document (tokens following the last occurrence of the current
   suffix), like Grave et al. 2017 continuous cache, with a learned gate.
   Gate (CPU): apply on existing 650M ckpt on eval-contract, measure dBPB. Kill if > -0.05.

3. Learned optimizer (meta-learned update rule). Meta-train a small update rule on many tiny
   tasks (VeLO-class), then apply to the 650M; A/B vs AdamW at 200 steps on 30M.
   Gate: >= 1.5x fewer steps to same loss, else drop.

4. Active data selection. Model picks the next batch from a stream by loss/novelty (max-loss or
   max-gradient norm, with dedup). Compare against random at equal tokens (32.77M).
   Gate: dBPB <= -0.02, else drop.

5. Length curriculum: short windows -> long windows over the run at equal FLOPs. Cheap test.
   Gate: BPB <= baseline - 0.02 at equal FLOPs.

6. Distil ENA/ECRD into weights (soft targets from exact suffix posterior). Gate: same as ECRD arm.

## Batch 2 (INVENT-2, 2026-12-21; EXPONENT-IDEAS-3.md)

7. SSB — Scope-Stack Attention Bias: deterministic causal stack of brackets/quotes/fences gives
   depth + paired opener pointer; small learned bias table + pointer-read (O(1) FLOP, <0.1%).
   Gate: probe match-attention / CE by depth on 650M (0.05 GPU-h); 25.4M byte 4000 steps +SSB vs
   AR 1.7274; KILL dBPB > -0.02, PASS <= -0.05 and bracket accuracy +10pp; shuffled-pointer control.

8. PAL — Prefix-Amortized LoRA: hypernet pools the document prefix (256-512 tok) into a low-rank
   dW (rank 8-16, zero-init), trained end-to-end during pretraining on suffixes; at eval one
   forward over the prefix, no test-time gradients. Gate oracle: rank-8 LoRA per 64 windows on 650M
   (<=0.3 GPU-h); KILL d > -0.05 or gain/FLOP < 1.5x; GO <= -0.30. GPU arm 1h: KILL d > -0.02.

9. CGW — Context-Gain Weighted objective: weights CE by excess r_t = max(0, CE_theta - H(q_c))
   using exact PPM k=4 entropy H from train.bin. Gate step 0 CPU: rho(CE,H), excess quartiles;
   KILL |rho|<0.1 or excess flat. GPU arm: KILL d > -0.02, PASS <= -0.05; shuffled-w control.

## GPU gate queue (after current card users: SG-Top1, verifier loop)
1. 650M baseline on eval-contract (needed for ENA/ECRD deltas)
2. ENA arm (1 GPU-h): kill dBPB > -0.05, screen <= -0.20
3. ECRD arm
4. DRR oracle forward (0.05 GPU-h)
5. PAL oracle (0.3 GPU-h), SSB probe (0.05 GPU-h), CGW step-0 (CPU)

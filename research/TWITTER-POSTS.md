# Twitter/X drafts — dormouse (EN; RU version on request)

Правила: только измеренные числа (journal/отчёт), одна мысль на пост, без «revolutionary».
Форматы: (A) измеренный выигрыш с механикой, (B) отрицательный результат, (C) разбор механизма.

## 1 — thread: 650M MoE on one 16 GB card

**1/** Our 650M-parameter MoE-Latent LM trains at **44k tokens/s on a single RTX 5070 Ti (16 GB)**, peak 6.6 GB.
Active params: 94.5M of 651.9M (14.5%).
550M tokens in ~3.5 h, one GPU, consumer hardware.

**2/** Architecture:
• 10 KDA (linear attention) + 5 MSA2-lite (block-sparse, O(S·k)) — no dense GQA at all
• AttnRes P1 (attention over depth) instead of plain residual
• 2-bit ternary weights, block 0 in nvfp4, activations nvfp4 (per-16 E4M3)
• AdamW 8-bit, fp4 checkpointing

**3/** Where speed came from (650M MoE, ms/step):
1093 ms (dense pretrain baseline) → 890 → 596 → 394 → 243 → 214 → **184.8**
Things that mattered: fused AttnRes mix, compact dropless dispatch (cap256 dropped 15% of assignments), fused fp4 quant, KDA pack/norm in one kernel, one-pass optimizer tail, CUDA graph.
A lot of it was not GEMMs: 65% of the step was pointwise/copies/Python.

**4/** Decode on the same model: **459 tok/s** single request (2.18 ms/token), 5,599 tok/s aggregate at batch 32, prefill 70 ms for 2048 tokens → **0.74 ms** on prefix-cache hit (95×).
KV in IsoQuant 3-bit: 520 B/token instead of 2,560 — 1M context = 0.52 GB.

**5/** What didn't work (measured, not vibes):
• Muon optimizer: +0.168 BPB vs AdamW8Bit on 200 steps (3 seeds)
• 4-bit optimizer states: +0.236 BPB (ZIP-SR: +0.30)
• loops from scratch: +0.06 BPB; post-training loop upcycle: +0.03
• mHC residual streams: +0.052 BPB
Negative results are half the work. We keep a log.

## 2 — negative results post

**Tried 4-bit AdamW states so a 2B model fits in 16 GB. It failed.**
Plain 4-bit: **+0.236 BPB** on a 200-step A/B. ZIP-SR (rounding in preconditioner space): +0.30.
4-bit optimizer memory isn't free quality-wise. We stayed at 8-bit and moved the memory savings to activations instead (fp4 checkpoints: BPB −0.015, peak −0.35 GB).

## 3 — MSA2 post

**We replaced dense GQA with block-sparse MSA2-lite in every attention layer.**
fwd+bwd speedup vs dense GQA: **2.16× at 8192 tokens, 7.10× at 32768**; FLOPs/token 3–8× lower; bf16 parity 1 ulp.
The surprise: at 2048 tokens it is only at parity — sparsity pays at long context, not short.

## 4 — ternary + nvfp4 post

**A 650M LM with 2-bit ternary weights at parity-ish quality.**
Block 0 switched from int4 to nvfp4 (per-16 E4M3 scales): −14.6% MSE at the same 4.5 bits, **−0.0058 BPB** on held-out.
Rotating weights before ternary quantization (Hadamard-64 per matrix): relative quantization error 79.7% → 70.3%, BPB −0.064 at 191M — and still not confirmed at 650M. We report the dispute.

## 5 — numbers post

**Budget reality on one consumer GPU (16 GB):**
• 650M MoE-Latent, 20 tokens/param = 13B tokens → ~3 days at 44k tok/s
• 2B (97.5M active) at 33.6k tok/s, 13.45 GB
• Dense 650M needs 5.49 MFLOP/token; MoE-Latent needs 0.889 — the only way a 650M-class LM trains on a desktop card.

## 6 — honest comparison

**Our 650M MoE-Latent vs dense 650M on the same data:**
equal-FLOPs short horizon: MoE wins.
equal tokens: MoE +0.078 worse, spending 5.4× FLOPs.
The map: sparsity buys FLOPs, not tokens. We are ~0.83 tok/param trained — data-limited, not architecture-limited.

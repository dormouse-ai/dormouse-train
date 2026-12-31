# EXP-SSB-PAL-RESULT (2026-12-21)

Verdicts: **SSB KILL** at step 0 (probe), **PAL KILL** at oracle.
No checkpoints written; no git commits. Artifacts:
`wt-v3/research/EXP-SSB-PAL-ssb-probe.json`,
`wt-v3/research/EXP-SSB-PAL-pal-oracle.json`.
Scripts: `wt-v3/tools/ssb_probe.py`, `wt-v3/tools/pal_oracle.py`,
`wt-v3/tools/ssb_screen.py` (prepared, selftest only, not trained).

## A. SSB step 0: 650M probe on eval-contract

Checkpoint `wt-phase0-snap/runs/lr2e5/attnres_2e5n/ckpt.pt` (step 4000),
eval-contract `train/data-eval-contract/heldout.bin` (64 x 2048 = 131,072 scored
tokens, 601,572 B, 0.066 GPUh incl. load/forward).

### Numbers

- Overall eval-contract BPB: **1.92917** (804,420.79 nats / 601,572 B / ln2).
- Delimiter tokens: 870 closer tokens = **0.664%** of scored tokens
  (487 bracket closers `)]}` + 383 quote closers `"”»`). Parser matched 810/870
  (93.1%) within the token stream.
- Per-token CE (bits/token), mean over class:
  - closers all: **8.476** (n=870)
  - bracket closers: **6.648** (n=487)
  - quote closers: **10.800** (n=383)
  - other tokens: **8.857** (n=130,202)
  - closer minus other = **-0.381 bits/token** (closers are easier, not harder).
    Bracket closers are -2.21 bits/token easier; quote closers are +1.94
    bits/token harder but are only 0.29% of tokens.
- Maximum headroom bound: if all closer-token CE were zeroed, total BPB gain
  would be only **0.0123 BPB** (brackets only: 0.0054 BPB; quotes only: 0.0069 BPB).
- Attention match at GQA layers (layers 2, 5, 8, 11, 14; the other 10 are KDA
  linear-attention layers with no softmax weight matrix), query = position
  predicting a closer token (c-1), n=810 matched closers:
  - layer 14: mean mass on matching opener 29.0% over heads, **max-head mean
    mass 87.8%**, **top1 any-head match 94.2%**, top5 any-head 98.0%.
  - layer 8: top1 any-head 57.3%, max-head mass 23.2%.
  - layers 2, 5, 11: top1 any-head 3.1%, 3.3%, 23.2%.
  - query = closer token itself at layer 14: top1 any-head 64.6%, max-head
    mass 47.2% (weaker).
- Depth CE (matched closers): depth 1 n=787, 8.222 bits/tok; depth 2 n=54,
  8.681; depth 3 n=4, 9.269; depth 0 n=25 (unmatched stack at window edge),
  15.893.

### Verdict: KILL

Closers already match openers on layer 14 at >80% (94.2% any-head top1, 87.8%
max-head attention mass), and the effect/headroom is <0.05: closers are 0.381
bits/token easier than other tokens, and the absolute BPB ceiling from making all
closers free is 0.0123 BPB < 0.05. Per gate, step 1 (25.4M byte LM 4000 steps
+SSB vs AR baseline 1.7274, shuffled-pointer control) was **not run**.

## B. PAL oracle: rank-8 LoRA per eval-contract window on 650M

Setup: 64 windows; prefix = first 512 scored tokens (input w[0:512] ->
targets w[1:513]); suffix = remaining 1536 scored targets. Rank-8 LoRA on 190
linear modules (attention projections + FFN shared/expert gate/up/down, all
non-router linears with both dims >=64), 5,898,240 trainable params. 60 Adam
steps per window, teacher forcing on prefix, batch 1, lr 2e-5. The checkpoint
was converted to dense effective weights (same ternary/int4 effective weights
as the native read, no fp4 activation quantisation for speed). 0.165 GPUh.

### Numbers (64 windows, paired on same suffix tokens)

- Base suffix BPB mean: **1.92674** (dense effective-weight path; true GPU
  whole-window probe BPB was 1.92917, delta 0.0024 BPB).
- Adapted suffix BPB delta: **-0.00731**, SE 0.00110, paired bootstrap 95% CI
  [-0.00953, -0.00528] (mean CE delta -0.02326 nats/token).
- Wrong-window control (LoRA trained on window i prefix, scored on window
  i+1 suffix): delta **-0.00026**, SE 0.00046 (approx 0 as expected).
- Prefix training loss: start ~6.1 nats, mean last-step 5.73 nats.
- Learning rate selection on 2 windows: lr 1e-3/3e-4/1e-4 overfit the prefix
  (train loss 0.001 to 3.7 nats) and degraded suffix by +0.20 to +0.98 BPB;
  lr 1e-5 to 3e-5 was the only stable range (best -0.006 BPB on 2 windows);
  lr 2e-5 was used for the full 64-window run.
- FLOP accounting: adaptation = 60 steps x 512 tok x 3 (fwd+bwd) = **92,160
  token-equiv/window** = 60x suffix scoring FLOP (1536 tok) or 45x full-window
  FLOP (2048 tok). With beta=0.28, E=0.7 and local base BPB 1.927, the measured
  delta maps to **1.022x** equivalent tokens. Gain/FLOP = **0.017x** for the
  oracle cost; even if amortised to one 512-token prefix forward (1.33x
  overhead) it is **0.766x**, both below 1.5x.

### Verdict: KILL

Both gates fail: paired delta BPB -0.0073 is worse than the -0.05 kill threshold
(and far from GO <= -0.30), and gain/FLOP is 0.017x (0.766x even amortised) < 1.5x.
Step 1 hypernet training was **not run**.

## What was not done

- SSB 25.4M byte LM 4000-step SSB vs AR 1.7274 screen and shuffled-pointer
  training control: skipped because step 0 KILLed. `ssb_screen.py` implements
  the bias table (2916 params) + rank-16 pointer read and passes its causality
  selftest, but was not trained.
- PAL hypernet training (step 1, 1 GPUh) and 2-seed confirmation: not run.
- PAL oracle full lr grid / early-stopping search beyond the 2-window lr sweep;
  no checkpoints saved, no per-window suffix byte-exact denominators (used the
  contract scored bytes/token 4.589630127).
- No GPU job was run while a foreign process held >2.5 GiB, except one early
  2-window PAL timing test that started when a foreign job held ~10.5 GiB
  (completed without OOM; no foreign process was touched). Final probe and
  full oracle ran with GPU at ~283 MiB used.

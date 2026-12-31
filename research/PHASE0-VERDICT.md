# PHASE 0 VERDICT — pretraining architecture decision at 650M (2026-12-18)

Manager record. Seed 7, 8192 tok/step (seq 2048 x pack_docs 4), 650M v3
(15L d1280, KDA:GQA 2:1, d_ffn 5120, vocab 32773, ternary+nvfp4, adamw8bit,
grad_checkpoint). Eval: data-agentic-special/heldout.bin, eval_batches 16,
eval_every 250 (16 windows; SE ~0.072 BPB at sigma 0.287). Tags MEASURED.

## Arms (all iso layer-applications ~491.4M)

| arm | form | passes | attnres | anchor | steps | tokens | layer-apps | final BPB | s/step | wall s | peak GiB |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| a | P1 plain | 1 | false | - | 4000 | 32,768,000 | 491,520,000 | 3.8689 | 0.861 | 3,443 | 10.067 |
| a2 | P1 + AttnRes | 1 | true | - | 4000 | 32,768,000 | 491,520,000 | **3.4683** | 1.323 | 5,291 | 9.973 |
| b2 | P2 + AttnRes | 2 | true | false | 2307 | 18,898,944 | 491,372,544 | 3.7286 | 2.174 | 5,015 | 10.071 |
| c2 | P3 + AttnRes | 3 | true | false | 1621 | 13,279,232 | 491,331,584 | 3.9937 | 3.393 | 5,499 | 10.472 |
| d2 | P3 + AttnRes + anchor | 3 | true | true | 1621 | 13,279,232 | 491,331,584 | 3.9018 | 3.658 | 5,930 | 10.841 |

Notes: a/a2 had weight_average=0.995 (EMA from step 1999); b2/c2/d2 had
weight_average=0.0 (EMA off; the EMA average.copy_to OOM'd b and c/d graph
capture OOM'd P3 at 8192 tok/step; P3 ran eager). Comparisons use the live-weight
eval (`bpb`), which is EMA-independent.
Timing is total wall of the arm (incl. EMA phase where enabled).
Eval curves (bpb): a 249:4.690 999:4.176 1999:4.201 2999:3.989 3999:3.869;
a2 249:4.643 999:3.991 1999:3.793 2999:3.592 3999:3.468;
b2 999:4.050 1499:3.909 1999:3.827 2306:3.729;
c2 1249:4.067 1620:3.994; d2 1249:4.011 1620:3.902.

## Gate readings (pre-registered, spec LOOP-PRELUDE-TRAINING-SPEC.md)

- G-pay vs plain A (B/C <= A-0.02 = 3.849): B passes (3.729), C fails (3.994),
  D fails (3.902).
- G-pay vs the stronger A2 diagnostic (P1+AttnRes; B/C <= 3.448): B/C/D all
  fail by +0.26 / +0.53 / +0.43.
- G-anchor: D <= C - 0.005 -> PASS (-0.092). Anchor only frames the pass>=2
  message; no effect on P1.
- G-gate (mean|gamma| > 0.01): b2 0.0470, c2 0.0465, d2 0.0476 -> PASS
  (absmax 0.9999/0.9998/0.9061).
- Per-pass CE present and ordered at eval: b2 [7.72]; c2 [8.25, 8.25];
  d2 [8.06, 8.06] vs final 7.53/8.06/7.88.
- G-flat (LOOP-H bits R32-R3): not measured in these arms (LOOP-H proto failed
  earlier at +0.0358 vs <=0.02).

## Decision

1. ADOPT **P1 + AttnRes** (attnres=true, loop_passes=1) as the architecture for
   the 500M-token run and subsequent v1 configs. It is the best arm at iso
   layer-apps AND iso-wall (~5.3 ks): -0.401 BPB vs plain P1 (3.869 -> 3.468;
   ~8x effective compute at alpha 0.05, where 10x would be ~-0.42 BPB),
   +54% wall, peak slightly lower (9.97 vs 10.07 GiB).
2. REJECT loop P2/P3 and anchor for the production architecture at 650M: at
   iso layer-apps they are +0.26 / +0.53 / +0.43 BPB worse than P1+AttnRes.
   Loop line is closed for the long run (no retune).
3. Caveats: single seed (seed 7); eval SE ~0.072 BPB per window-set (16
   windows); a2 EMA-on vs b2/c2/d2 EMA-off asymmetry; AttnRes overhead is not
   in layer-apps (per-app wall a2 0.0882 s vs b2 0.0836 s).
4. Next (before the 500M run): LR ladder, single-wide SwiGLU vs ffn2 A/B at
   650M, speed stack (<=2 GPU-h; gate >=1.15x); then the 500M run with
   attnres=true, eval contract heldout (64 windows) for the long run.

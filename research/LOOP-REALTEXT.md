# LOOP-REALTEXT: production loop form vs deeper twin on real text, isoFLOP

Question: does the B-none loop form (residual + injection + no post-LN) match a
deeper twin on real text at equal FLOPs over a pretrain-scale short run?
Prior evidence: synthetic B-none learns seen depths but not chain-depth
(`research/LOOP-INJECT.md`); real-text passsup p1 (3L pure+normed) was flat
P2..P64; production SFT loop degrades by P32. The B-none residual form on real
text was never measured. This run measures the pass axis on real text.

## Decisions before training (2026-12-12 resume)

Form choice: production form as-is, labelled honestly. `looprt_loop.toml` is the
production B-none analogue (residual + anchor injection 0.1 + no post-LN +
per-pass CE 0.5); no new mechanism and no flag change mid-run. Deviations from
proto B-none are listed under "Exact forms" below.

Resume choice: restart DEEP fresh, do not resume step 2991. The interrupted
journal's `code_identity` dirty blobs no longer match the tree:
`model/quant.py` and `model/lowbit_mm.py` changed at 16:52:19-22, during the
run (checkpoint saved 16:52:57, SIGTERM at step 2991). `model/loops.py`,
`model/model.py`, `model/block.py` blobs are unchanged. The quant/lowbit edits
look inert for this config (`_BWD="off"`: fp4 dw/dx arms gated off, scalar
scales), but the recorded blobs are not in the git object store, so the exact
diff cannot be verified. Per the brief, `--allow-code-drift` needs verified
unchanged config-relevant code; that test fails, so both arms restart fresh
on the current tree with identical launch flags (`--steps 6000`). The
interrupted run is preserved at `runs/looprt_deep_step2991_interrupted/`
(last eval: step 1999, BPB 2.49863, batches=8 live).

Steps correction: the table below says 8000 steps from the config `tokens`
field; the actual launch overrides with `--steps 6000` (journal
`start.steps=6000`), in both the interrupted run and this restart. Tokens
seen = 6000 x 8192 = 49.152M per arm; block applications total =
6000 x 8192 x 12 = 5.89824e8 per arm. isoFLOP arithmetic: same d768 block
shapes, 12 block applications per token in both arms (DEEP 12 distinct x1,
LOOP 6 distinct x2), embedding/head once per token in both; distinct params
191.35M vs 97.82M is the treatment, FLOPs/token match by applications x
per-application block FLOPs, not by distinct count.

## Exact forms trained (production code, no new mechanism)

`src/dormouse_train/model/loops.py:346-348` (`run_loop`, residual branch):
extra pass output `h <- h + beta * (window(h) - h)`,
`beta = clamp(sigmoid(W h + b + exposure), 0.05, 1)` per token.
No post-LN on the pass output (post-LN exists only in the `pure` form,
`loops.py:345`, via `loop_pure_norm`). Pass input is `h` itself; the
injection analogue is the anchor blend (`loops.py:349-353`,
`h <- (1-lam) h + lam * anchor`, `anchor` = window input,
`model.py:679-688,796`), `lam = sigmoid(theta)`, `theta` init from
`loop_anchor=0.1`. Per-pass CE: `loop_loss_weight=0.5` scores both passes
(passsup/SFT-loop precedent; production pretrain default is 0.0).

Deviation from proto B-none (`tools/loop_inject_proto.py`, LOOP-INJECT.md):
proto starts `h0=0` and feeds `Block(h+x)` each pass, fixed P, no gates.
Production starts from the first traversal's output, feeds `h`, and writes
through a learned gate + anchor. This is the `three_block_b.toml` production
analogue of B-none, trained here as-is; no code was changed.

## Arms (isoFLOP)

Pairing chosen: 6 distinct layers x 2 whole-stack passes vs 12 distinct x 1.

| | DEEP | LOOP |
|---|---|---|
| layers (distinct) | 12 | 6 |
| passes trained | 1 | 2 (whole stack) |
| block applications / token | 12 | 6 x 2 = 12 |
| total params | 191,351,292 | 97,823,096 |
| steps (tokens/step 8192) | 8000 | 8000 |
| tokens seen | 65,536,000 | 65,536,000 |
| block applications total | 1.180e9 | 1.180e9 |

Per-token block FLOPs are identical (same block shapes; embedding/head once
per token in both). Applications x params-per-application match exactly.
Deviation: 8000 steps instead of 12000 (shared-GPU timebox; both arms equal,
so the comparison is unaffected). Both arms: `configs/looprt_{deep,loop}.toml`,
train138m skeleton verbatim (d768, 12 heads/2 KV x64, d_ffn 3072, ternary,
nvfp4, embed_rank 128, hi_precision_blocks 1, MoE 1+1), data
`data-token-hard15` TokenBin, seed 7, batch 1 x pack 4 x 2048.
LR: identical both arms, `lr=1e-5`, warmup 1%, WSD, min ratio 0.1
(production train138m value; no scaling — same width/batch/tokens, weight
sharing is the treatment). Eval in training: held-out TokenBin,
`eval_batches=8`, live weights.

## Results (filled after training)

| arm | final BPB (live, batches=8) |
|---|---|
| DEEP | 1.565519 (journal live eval, step 5999, batches=8) |
| LOOP (P=2) | 1.753071 journal live; 1.937827 ckpt-reproducible (pass_curve, live, batches=8) |

Margin: LOOP worse than DEEP by +0.188 BPB on the journal basis and +0.372 on
the ckpt-reproducible basis. Both exceed the +0.03 rejection gate.

Journal-vs-ckpt discrepancy (LOOP only, unresolved): the trainer's in-process
live eval reads 1.753071, but the saved checkpoint scored fresh reads 1.937827
(loss 4.883578 nats, stable across repeated fresh evals; `quant.prepare`,
low-bit prepare and exposure tweaks do not move it; ckpt exposure=2.2031,
gate bias~0, anchor theta=-2.2031). DEEP has no such gap: pass_curve on the
DEEP step-4000 checkpoint reads BPB 1.762329 vs journal step-3999 live
1.763146, so the instrument and the journal agree for the non-loop arm. The
LOOP gap is therefore in-process trainer state specific to the loop path.
Both LOOP numbers are reported; the verdict is the same on either.

DEEP final checkpoint save failed on ENOSPC (root fs 100% full, 519 MB free;
`torch.save` zip error at trainer.py:935). DEEP completed all 6000 steps and
journaled the step-5999 eval; its step-4000 ckpt is intact. LOOP therefore
wrote to tmpfs (`out = /tmp/opencode/looprt_loop` in looprt_loop.toml, the
only config change; out path is not a resume key). Code hashes
(loops/quant/lowbit_mm/model/block/trainer) were identical at both arm starts.

Gate: LOOP <= DEEP + 0.01 -> viable; LOOP worse by > 0.03 -> rejected.

## Pass curve (LOOP arm, TokenBin held-out, batches=2, live weights)

Measured with `tools/pass_curve.py --weights live --batches 8` on the LOOP
final ckpt (TokenBin held-out, batches=8):

| passes | loss (nats) | BPB |
|---|---|---|
| 1 | 8.365092 | 3.319309 |
| 2 (trained) | 4.883578 | 1.937827 |
| 4 | 7.864500 | 3.120672 |
| 8 | 11.372612 | 4.512707 |
| 16 | 14.185754 | 5.628976 |
| 32 | 14.791916 | 5.869504 |

The curve is not monotone-improving past the trained budget: it degrades
immediately (P4 already +1.18 BPB vs P2) and keeps worsening to P32. The
scaling gate (monotone to P8+) fails.

## State norm / divergence

From `/tmp/opencode/looprt_probe.py` (hook on blocks[loop_end-1] for pass 1,
`on_pass` states for passes 2-32, held-out windows 0 vs 1, P=32, live ckpt):

| pass | state RMS (win0) | rel. divergence | cos(win0,win1) | cos to prev |
|---|---|---|---|---|
| 1 | 4.358 | 1.1749 | 0.364322 | - |
| 2 | 12.024 | 0.8530 | 0.661608 | 0.851959 |
| 4 | 29.625 | 0.5861 | 0.847471 | 0.992971 |
| 8 | 59.747 | 0.3498 | 0.952813 | 0.999402 |
| 16 | 96.148 | 0.1641 | 0.989879 | 0.999960 |
| 32 | 120.700 | 0.0540 | 0.998780 | 0.999997 |

State RMS inflates monotonically (4.4 -> 120.7, state_absmax 490.5) with no
saturation by P32, while the two inputs' states converge (cos 0.9988,
rel. divergence 0.054 at P32): extra passes contract toward an
input-insensitive state. That is the mechanism behind the degrading curve.

## Verdict

REJECTED for pretrain. At equal applications/token, tokens, seed, LR and code,
LOOP (6 distinct x2) finishes +0.188 BPB behind DEEP (12 distinct) on the
journal basis (+0.372 ckpt-reproducible), far outside the +0.01 viable / +0.03
rejected band. Past the trained P=2 the pass curve degrades monotonically
(P4 3.12, P8 4.51, P32 5.87 BPB) and the state norm inflates 27x while
two-input states collapse onto each other, so there is no usable pass-scaling
axis either. The production residual+anchor+per-pass-CE form does not beat
depth on real text at isoFLOP in this run; do not carry it into pretrain.

## Run record

- Device: GPU0 only (`CUDA_VISIBLE_DEVICES=0`, RTX 5070 Ti), nvidia-smi checked
  before each launch; GPU1 untouched. Wall: DEEP fresh 1817s (incl. failed
  final save), LOOP 1645s, evals/probe ~6 min; total ~68 min. Full 6000 steps
  both arms (not screening).
- DEEP: `CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m dormouse_train.cli train
  --config configs/looprt_deep.toml --steps 6000 --device cuda`
- LOOP: same with `configs/looprt_loop.toml` (out on tmpfs, see above).
- Curve: `tools/pass_curve.py --config configs/looprt_loop.toml --ckpt
  /tmp/opencode/looprt_loop/ckpt.pt --passes 1,2,4,8,16,32 --batches 8
  --weights live --device cuda`
- Probe: `.venv/bin/python /tmp/opencode/looprt_probe.py --config
  configs/looprt_loop.toml --ckpt /tmp/opencode/looprt_loop/ckpt.pt
  --passes 32 --device cuda` (full JSON in /tmp/opencode/looprt_probe_out.json).

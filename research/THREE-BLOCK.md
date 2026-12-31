# THREE-BLOCK: 3-block looped Turing-controller vs 12 distinct layers at equal params

Question: is the 12-layer choice beaten by 3 shared wide blocks looped
(identical params), i.e. 3 blocks as a Turing-style controller iterated
per pass? Decision thresholds (pre-registered in task):
B within 0.02 BPB of A at 800 steps => viable backbone; A wins by >0.05 => 12L stands.

## 1. Shapes (measured builds, not hand arithmetic)

A = `configs/train138m.toml` verbatim (arm config `configs/three_block_a.toml`):
12 layers, d768, heads 12x64, kv2, d_ffn3072, pattern kda,kda,gqa x4,
embed_rank128, ternary QAT, block0 int4, MoE 1 expert + 1 shared
(= 2 SwiGLU FFNs/block, router inert at 1 expert).

B solved from the real builder (`DormouseModel`, meta grid + real CPU build):
3 layers, pattern kda,kda,gqa (2 KDA + 1 GQA), d_model search with
d_ffn = 4*d_model, n_heads = d_model/64 (head_dim 64, n_kv 2 tiles heads,
so d must be a multiple of 128):

| d_model | d_ffn=4d | total params | vs A |
|---:|---:|---:|---:|
| 1024 | 4096 | 87,129,801 | -54.5% |
| 1152 | 4608 | 108,998,477 | -43.0% |
| 1280 | 5120 | 133,424,081 | -30.3% |
| 1408 | 5632 | 160,406,613 | -16.2% |
| 1536 | 6144 | 189,946,073 | -0.73% |
| 1664 | 6656 | 222,042,461 | +16.0% |

Fine solve at d=1536: each +64 of d_ffn adds 3 blocks x 2 SwiGLU x 3 x 1536 x 64
= 1,769,472 params, so d_ffn* = 6144 + (191,351,292-189,946,073)/1,769,472 x 64
= 6194.8 -> grid choice **6208** (ratio 4.042). Pure-ratio 6144 (-0.73%) also
in the +-2% band; 6208 chosen for closest params (+0.19%).

(The earlier hand numbers 2200 and ~1542 are both superseded: 2200 counted
one FFN per block; the builder count at 1536/6144 is 189.9M because KDA/GQA
attention and the factored embedding do not scale with the MLP term.)

### Param table (real CPU builds of the arm configs, this session)

| group | A (12L/d768) | B (3L/d1536, d_ffn6208) |
|---|---:|---:|
| blocks total | 187,057,916 | 187,312,331* |
| per KDA block (attn / mlp / norms) | 1,456,981 / 14,156,551 / 1,536 | 5,273,953 / 57,214,471 / 3,072 |
| per GQA block (attn / mlp / norms) | 1,376,260 / 14,156,551 / 1,536 | 5,111,812 / 57,214,471 / 3,072 |
| embedding (factored rank128) | 4,292,608 | 4,390,912 |
| final norm | 768 | 1,536 |
| loop extras (gates 7x(d+1) + anchor 7) | 0 | 10,766 |
| **TOTAL** | **191,351,292** | **191,715,545 (+0.19%)** |

*block0 differs by -16 params (int4 scale accounting, as in A).

## 2. Training protocol (800-step GPU run; identical except stated)

Recipe = production pretrain (`train138m`) + 800-step screening precedent
(`research/RANK-CHOICE.md` sec.2): seed 7, batch1 x seq2048 x pack4
(8192 tok/step, 6,553,600 tokens), WSD, eval_batches8 every 200,
lr_A 6.25e-5, lowbit off both arms, ternary QAT both.

Stated deltas only:
- B width lr: repo width rule (train138m comment, exponent 0.44):
  lr_B = 6.25e-5 x 2^-0.44 = 4.61e-5.
- B loop: passes sampled {2..8}/step (`loop_depth_sampling`, min2),
  window = whole stack [0,1], residual form, anchor injection
  `loop_anchor=0.1` (window input x mixed into each extra pass),
  no post-LN (residual form), per-pass CE `loop_loss_weight=0.5`,
  gates start open (bias 2.2, zero-init weights => beta~0.90,
  production analogue of ungated proto B-none `h <- Block(h+x)`).
  NOTE: production residual loop blends `h+beta(Window(h)-h)` then
  anchor-mixes x; it is not the proto's literal in-window `h+x` input.
  That wiring gap is logged in NEXT-MODEL-ARCH-v2, not fixed here.
- B cuda_graph=false (depth sampling forbids capture); A keeps graph.
  Math identical, wall differs. B needs DORMOUSE_LOOP_CHECKPOINT=1
  (per-pass recompute, exact) or 8 passes of uncheckpointed activations
  at 8192 tok/step exceed a shared card.

## 3. Results

GPU queue (measured `nvidia-smi`, 2026-12-12 00:46-01:11 +03): RTX 5070 Ti
11.2-14.5 GiB used, 73-100% util, compute procs from loop/JEPA agents
(step_jepa2 x2 3144MiB ea, litmatch_jepa 1890MiB, litmatch_tape 1184MiB,
loop_inject_proto 630MiB, later a new 4686MiB proc; elapsed 12-38 min at
polls, steps 2000-12000). 10-min queue-wait expired with GPU still busy;
no proc killed. No 800-step BPB curve was produced.
CPU screening labelled in sec.4 is NOT the 800-step verdict run and
does not apply the 0.02/0.05 thresholds.

## 4. CPU screening (labelled, fallback after GPU queue deadline)

Machine load ~45 on 20 cores during CPU runs (other agents), so CPU
wall times are contention-inflated and reported as-is.

- Builds (CPU, real): A 191,351,292; B 191,715,545 (sec.1). Both arm
  configs pass production `validate()`.
- A seq512/batch1 probe (killed at step1, infeasible to scale): init
  heldout BPB 4.4164 (8 batches); step1 loss 11.1407 nats, gradnorm
  84.0 (pre-clip), dt 132.09s at 512 tok/step contended.
- A smoke seq256/batch1, 3 steps, eval_batches=2, wall 295s:
  init heldout BPB 4.4422 -> final 4.2514; step losses 11.166 (s1) /
  11.045 (s3) nats, gradnorm 86.9/31.9 pre-clip, hidden_rms 1.0000.
  (Different seq/batch/windows than B smoke: not an A/B comparison.)
- B smoke seq128/batch1, 2 steps, eval_batches=1, wall 493s,
  DORMOUSE_LOOP_CHECKPOINT=1: depth sampling drew passes 7 then 8;
  losses 16.663/16.251 nats (total incl. per-pass CE), gradnorm
  105.0/79.1 pre-clip, state_absmax 12.63 -> 14.75 (growing at init),
  init heldout BPB@8passes 4.2642 -> final 4.3007. Plumbing verified:
  sampled-depth forward, per-pass CE, loop backward, finite grads.
  Flag: at init with open gates the wide loop's train loss sits above
  ln(vocab)=10.4 nats while final-pass eval is ~10.8 nats; early-pass
  states are the cost. 2 steps cannot show whether training fixes it.

## 5. Execution-depth extrapolation + queue commands

Eval protocol: production `heldout_loss`/`bpb`, 8 batches, same seed.
Passes >8 trained max: production gates/anchor have 7 extra-pass slots;
extrapolation repeats the LAST trained gate+anchor for each extra pass
(same final iteration), stated in `threeblock_extrap.py`.

Exact GPU commands (from `/home/sehaxe/dormouse2/train`, GPU free):

```
.venv/bin/python -m dormouse_train.cli train --config configs/three_block_a.toml --steps 800 --device cuda
DORMOUSE_LOOP_CHECKPOINT=1 .venv/bin/python -m dormouse_train.cli train --config configs/three_block_b.toml --steps 800 --device cuda
.venv/bin/python /tmp/opencode/threeblock_extrap.py --config configs/three_block_b.toml --checkpoint runs/threeblock_b/ckpt.pt --device cuda
```

BPB curves read from each `runs/threeblock_*/run.jsonl` eval records
(steps 200/400/600/800); tok/s from journal median step rate.

## 6. Verdict

NOT MEASURED: GPU stayed busy past the 10-min queue deadline
(00:46->00:56, still 14.5GiB/100% at 01:11 with a new 4.7GiB proc),
so no 800-step BPB curve exists and neither threshold (B within
0.02 = viable; A by >0.05 = 12L stands) can be applied. What is
measured: param equality from real builds (B +0.19%, sec.1), config
validation, and CPU loop plumbing (sec.4). Run sec.5 commands when
the card frees; expected B wall ~5x A per step (avg 5 passes x wide
blocks vs 12 narrow: per-token FLOPs ~1.9 vs 0.38 GFLOP, arithmetic).

## 7. Confirm-3seed (2026-12-12): seeds 1 and 2 added, GPU0 sequential

Protocol identical to run2 seed0 (800 steps, same configs/data/eval),
except trainer seed. Seed mechanism: `[train] seed` in the toml
(`trainer.py:167` `torch.manual_seed`, plus data batch sampling);
no CLI seed flag exists, so derived configs
`configs/three_block_{a,b}_s{1,2}.toml` differ from
`three_block_{a,b}.toml` only in `seed` and `out`
(verified by diff). Existing run labelled seed0 here is trainer
seed 7 (both original configs). Device: GPU0 RTX 5070 Ti pinned
(`CUDA_VISIBLE_DEVICES=0`; pre-launch 1140-1896 MiB used, 0-3% util,
poll threshold <=3072 MiB and <50% util, <=600 s; no process killed,
GPU1 unused). Commands (from `/home/sehaxe/dormouse2/train`):

```
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m dormouse_train.cli train --config configs/three_block_a_s{1,2}.toml --steps 800 --device cuda
CUDA_VISIBLE_DEVICES=0 DORMOUSE_LOOP_CHECKPOINT=1 .venv/bin/python -m dormouse_train.cli train --config configs/three_block_b_s{1,2}.toml --steps 800 --device cuda
```

All rc=0. Params built (meta build of derived configs, this session,
same as sec.1): A 191,351,292; B 191,715,545 (+0.19%).
BPB from journal `bpb` eval rows (steps 199/399/799 = @200/@400/@800,
live weights); seed0 verified in `runs/threeblock_{a,b}/run.jsonl`
and `/home/sehaxe/night-2026-12-12/run2/REPORT.md` sec.1
(A 3.270540, B 2.997736).

| arm/seed (trainer) | BPB@200 | BPB@400 | BPB@800 | peak GiB (journal max) | wall |
|---|---:|---:|---:|---:|---:|
| A seed0-label (7) | 3.732445 | 3.552643 | 3.270540 | 2.430 | n/a in journal |
| A seed1 (1) | 3.847147 | 3.633244 | 3.506143 | 2.426 | 276 s |
| A seed2 (2) | 5.508767 | 3.695245 | 3.317040 | 2.426 | 288 s |
| B seed0-label (7) | 4.541555 | 3.689045 | 2.997736 | 6.717 | n/a (run2 resume 600-800: 288 s) |
| B seed1 (1) | 4.392753 | 3.989748 | 3.512343 | 6.479 | 1114 s |
| B seed2 (2) | 7.781095 | 4.984861 | 6.838683 | 6.481 | 1192 s |

3-seed BPB@800: A mean 3.3646 ± SD 0.1248 (sample, n=3);
B mean 4.4496 ± SD 2.0850. Mean diff B-A = +1.0850.

**Verdict (pre-declared rule): A ahead by >0.05 mean -> 12L stands.**
Not the grey zone (that is only -0.02..+0.05 diff). Driver note:
the gap is one diverged B run, not uniform: B seed2 loss exploded
around step ~500 (journal max loss 29671.9 at step 534;
BPB@600 13.0140, recovering only to 6.8387 @800). Excluding B seed2,
B (s0+s1 mean 3.2550) beats A (s0+s1 mean 3.3883) by 0.1333, so the
stands verdict is divergence-driven and rests on B's instability at
seed2 under this protocol. B wall is ~4x A (1114-1192 s vs 276-288 s)
and peak ~6.5 vs 2.43 GiB in every seed.

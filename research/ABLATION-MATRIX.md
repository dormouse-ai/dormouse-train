# Ablation matrix: gate 3

2026-12-08. Gate 3 means: disable the mechanism on the same checkpoint, same batch, same seed, and measure the output. A flag set or a counter moving is not evidence. Every pair below is deterministic; the numbers are the finding.

## Checkpoints and batches

| checkpoint | params | step | used for |
|---|---:|---:|---|
| `runs/demo26m` | 26.8M, 7x512, byte vocab 257 | 15000 | ternary, weight average, packing, clip, fused Adam, graph |
| `runs/full_tech_loops` | 17.8M, 3x768, 12 passes | 6000 | block 0, per-pass supervision, spectral bound |
| `runs/eyes` | 17.8M, 3x768, 6 passes, nvfp4 | 5000 | nvfp4, weight average |

`runs/dense2` has a 2.87 GB checkpoint but its trainer was live on the same card (10.6 GiB, 100% GPU) through the whole run, so it was not loaded. The 17.8M files are the project's 3x768 loop stack; the mechanisms tested on them are present in their configs.

Forward pairs read the checkpoint's own held-out stream: demo26m batch 0, seq 1024; eyes batch 0, seq 512; full_tech_loops batch 0, seq 512. Step pairs use the same held-out batches for both arms, the same build seed, and the same initial checkpoint state.

## Matrix

In the CE columns, "enabled" is the mechanism on and "disabled" is the ablated arm. Delta is the disabled arm minus the enabled arm.

| mechanism | how disabled | enabled | disabled | delta | gate 3 | note |
|---|---|---|---:|---:|---:|---|---|
| ternary weights | read unquantised `scale*w/mean|w|` instead of `scale*round(...)` | CE 1.9891 | CE 3.5978 | +1.6087, max dlogit 18.32, cos 0.9540 | pass | demo26m. The raw fp32 shadow without the scale reads CE 5.5641: that arm drops the learned scale too, not just the code. |
| block 0 at 4 bits | `hi_precision_blocks=1` to 0, block 0 becomes 2-bit ternary | CE 6.9203 | CE 7.5169 | +0.5967, max dlogit 8.96, cos 0.9847 | pass | full_tech_loops. No trained 2-bit scale exists; it is sized from the int4 shadow, the only same-weights 2-bit arm. |
| nvfp4 | `lowbit_mode=nvfp4` to `off` | CE 7.0625 | CE 7.0912 | -0.0287, max dlogit 0.344, cos 0.999891 | pass (small) | eyes, 336 fp4 calls in stats. The checkpoint was trained with nvfp4; the 3.4-nat figure came from a diverged 100M checkpoint, not this one. |
| graph | `cuda_graph=false`, eager `train_step` | step 0 loss 2.1362 | step 0 loss 2.1362 | step 0 0.0000; max over 5 steps 0.00195; weight after capture 0.0 | pass (exact step 0) | demo26m, seq 512. Step time 0.137 s graph vs 0.480 s eager, 3.51x. Drift after step 0 is ternary code flips from optimizer arithmetic, not the capture. |
| packing | `pack_docs=4` to 1 at the same tokens (4 windows in one batch) | CE 1.87337 | CE 1.87337 | 0.0000; max dlogit 0.0; 51.0k vs 48.7k tok/s | **fail: output-inert** | demo26m, 4096 tokens. Forward 0.0330 vs 0.0331 s. The 5.8x claim did not reproduce; it is 4x tokens per optimizer step at fixed step count, i.e. batch scaling, not packing. |
| fused Adam | AdamW8Bit `mode=triton` to `loop` | CE 2.0223 | CE 2.0210 | dCE +0.00131; max dweight 1.6138, mean 0.0481 (20 steps, lr 5e-6) | pass | demo26m. At lr 5e-4: max dweight 51.74, dCE +7.43. Direct 20-step kernel test 3.6e-6 vs loop; `batched` is 0.0. Ternary code flips amplify the ulp difference. Optimizer-only 9.58x. |
| KDA | replace with GQA at equal parameters | n/a | n/a | n/a | untestable | No equal-parameter GQA twin at the same weights exists; KDA weights cannot be reinterpreted as GQA. Requires retraining. |
| tape | zero the read, shuffle the bank | n/a | n/a | n/a | untestable | 0 of 40 checkpoints has `tape_cells>0`. No trained bank to zero. |
| pyramid | exhaustive scan instead of descent | top-1 0.80625 | top-1 0.80625 | agreement 1.0000; in-model dCE 0.0000 | **fail in-model** | Not imported by the forward path. Against signed exhaustive: 0.9219 at 4096 keys, 0.8063 at 65536. The descent is exact; the relu transform is the cost. |
| facts written | empty the slot store | n/a | n/a | n/a | untestable | 0 checkpoints with `slot_bits>0`; the read map is trained, so an empty store on a fresh model is not the mechanism. |
| FFN row facts | freeze the router | n/a | n/a | n/a | untestable | 0 checkpoints with `memory_ffn_rows>0`. The table and router must be trained. |
| weight averaging | raw last checkpoint instead of `model_average` | CE 1.9880 | CE 1.9891 | -0.00107, cos 0.99471 | pass (small) | demo26m, 353 EMA updates. eyes: CE 7.1814 averaged vs 7.0476 raw, +0.1338, cos 0.999871. The -0.018 BPB claim is not reproduced and the sign flips between checkpoints. |
| gradient clip | `clip=1.0` to no clip (`inf`) after a step with grad norm 10.0 | CE 1.4549 | CE 1.4547 | +0.000130, max dweight 2.60e-4 | pass (weak) | demo26m, one step, loss scaled 1.323x to force the large gradient. The code refuses `clip=0`; `inf` is the no-clip arm. |
| inter-block norm | remove it | n/a | n/a | n/a | absent | No module or config flag exists in this checkout. The only norm between blocks is `Block.norm1` (pre-norm); removing that is a different mechanism, so it was not tested. |
| per-pass supervision | `loop_loss_weight=0.5` to 0 | CE 6.3367 | CE 6.3517 | +0.01492; per-pass mean +0.01123, max 0.01242 | pass | full_tech_loops, 5 steps, lr 2.5e-4, eval on 11 passes with `loop_agree_stop=1.0`. The supervised arm is better at every pass. |
| spectral bound | no `SpectrumBound` after each optimizer step | CE 7.5368 | CE 6.3407 | -1.1961; cos 0.999942 vs 0.999894 | untestable (invalid pair) | The checkpoint predates the 2026-12-07 bound fix; the current bound rescales 20-21 matrices per step and costs 1.20 nats. No checkpoint trained with the current implementation exists. |

## Inert mechanisms, must be removed or fixed

**Packing is inert in the output.** Delta CE 0.0000, delta logits 0.0000. At equal tokens it buys 1.05x, not 5.8x; the 5.8x is a per-step token count, not a per-token speedup. Remove it from the model-mechanism claims or restate the claim as a data-layout/batch lever.

**Pyramid is inert in the model.** It is not imported by the forward path, so disabling it changes nothing (delta CE 0.0000). As an index the descent is exact against its own transformed exhaustive scan (agreement 1.0000), but the relu transform loses 7.8% top-1 at 4096 keys and 19.4% at 65536 keys against signed exhaustive. Wire it with that cost, or remove it from the matrix.

**Inter-block norm is absent.** There is no implementation or flag. The claim in `BEST-CONFIG.md` and `TRAINING-RECIPE.md` has no code here; implement it and run gate 3, or delete the claim.

## Fix before any claim

The current spectral bound damages the only loop checkpoint available: it rescales 20-21 matrices per step and raises CE by 1.1961. That checkpoint was trained before the 2026-12-07 fix, so the pair is not a valid enable/disable test of the shipped code. Retrain one 12-pass model under the current bound, then repeat gate 3.

Fused Adam changes the output after 20 steps because ternary code flips amplify a 3.6e-6 arithmetic difference to a 1.61 weight difference at lr 5e-6, and to a 51.7 weight difference at lr 5e-4. It passes gate 3, but it is not a bit-exact drop-in and must not be used for a reproducibility claim.

## Untestable without retraining

KDA (no equal-parameter GQA at the same weights), tape (no checkpoint with cells), facts written (no checkpoint with slots), FFN row facts (no checkpoint with addressed rows), spectral bound (no checkpoint trained with the current code).
